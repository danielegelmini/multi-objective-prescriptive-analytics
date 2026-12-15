# Supporting Users in Multi-Objective Prescriptive Analytics via Pareto Exploration

Code of my master's thesis (University of Padua, Department of Mathematics "Tullio Levi-Civita", 2026).

While a business process case is still running, the method recommends its **next step** (the next activity and the
resource that should perform it) to improve **several KPIs at once** (here, the outcome of the case and its remaining
time). Instead of merging the KPIs into a single weighted utility fixed in advance, it returns a few alternatives
spread along their **Pareto front**, and it recommends a step only when the **calibrated predictive uncertainty** says
it is likely enough to improve at least one KPI over letting the case continue without a recommendation. The
recommendations are evaluated in **simulation**: a simulator discovered from each log continues every running case
both with and without the recommended step.

![Method and evaluation](docs/images/method_and_evaluation.png)

## Contents

- [How the method works](#how-the-method-works)
- [How it is evaluated](#how-it-is-evaluated)
- [Results](#results)
- [Repository structure](#repository-structure)
- [Installation](#installation)
- [Data](#data)
- [Running the pipeline](#running-the-pipeline)
- [References](#references)
- [License](#license)

## How the method works

The method builds on the multi-objective framework of Le et al. (CAiSE 2026) and changes how the candidate steps are
scored and chosen.

**Offline phase**, from the historical event log:

- **Feasibility prescription module.** A transition system with a window of the last *w* = 5 activities restricts the
  candidates of a running case to the (activity, resource) pairs observed after similar prefixes. Rare continuations
  are removed: next activities seen in less than 1% of a window's continuations, and resources that performed an
  activity after that window in less than 5% of its occurrences (the most frequent resource is always kept).
- **One predictive model per KPI.** Gradient-boosted trees (CatBoost), on prefixes encoded with activity frequencies
  and on the candidate next step: a classifier for the outcome and a regressor for the remaining time (learned as
  log(1 + days) and mapped back through a truncated log-normal). Each model is a *virtual ensemble* (posterior
  sampling), so every estimate comes with its aleatoric and epistemic uncertainty, and it is **calibrated**
  (temperature scaling for the classifier, sigma scaling for the regressor). The training set also contains each
  prefix "without a next step", the baseline used online.

**Online phase**, for every running case:

1. **Exhaustive evaluation.** Every feasible (activity, resource) pair is scored by both models, and so is the
   *baseline*: the same prefix with no recommended step, i.e. the case left to continue as it would anyway.
2. **Confidence filter.** For each KPI, the ensemble members give the probability that the candidate beats the
   baseline (a paired comparison, Student-t over the members). A candidate is kept only if this probability exceeds
   0.5 for at least one KPI.
3. **Pareto front.** The surviving candidates are compared on the estimated outcome (maximize) and remaining time
   (minimize); the non-dominated ones form the front.
4. **Selection.** Up to *k* = 5 candidates spread along the front are selected by solving a p-dispersion problem
   (MILP), and returned to the decision-maker, who chooses the trade-off case by case.

![Pareto front of a running case](docs/images/pareto_front_example.jpg)

*A running case of BPIC2012: the candidate steps (circles), the ones discarded by the confidence filter (grey), the
Pareto front (orange), the selected recommendations (crosses) and the baseline without a recommendation (black
diamond).*

## How it is evaluated

The logs record what happened without recommendations, never what would have happened with them, so the
recommendations are assessed in a simulated environment:

- **Train/test split.** The split time *t*<sub>split</sub> is the earliest time at which 80% of the cases are complete.
  Cases completed by then are the training set; cases running at *t*<sub>split</sub> are cut there, and each one asks
  for a recommendation.
- **Simulator.** A [ProSiT](#references) simulation model is discovered from the whole log on a Petri net that replays
  every trace (the directly-follows graph, "activity defines place"), so that every recommended step can be applied.
  In BPIC2012 and BPIC2017, whose logs do not record when an activity starts, the start times are first estimated with
  the simulation-based method of Vinci et al.
- **Simulated comparison.** Every running case is simulated 10 times continuing with the recommended step and 10 times
  without a recommendation. The baseline runs were also checked against the real cases.

Two research questions:

- **RQ1** — How often do the recommendations lead to actual improvements in one or more KPIs?
- **RQ2** — How large are the improvements?

Four real-life logs are used, with two KPIs: the **outcome** (a loan offer accepted in BPIC2012 and BPIC2017; no
corrective adjustment in BAC) and the **remaining time** of the case.

| Log | Cases | Events | Activities | Resources | Mean duration (days) | Positive cases |
|---|---:|---:|---:|---:|---:|---:|
| BAC (bank account closure) | 29,029 | 205,756 | 13 | 654 | 16.2 | 82.4% |
| BPIC2012 (loan applications) | 4,685 | 62,114 | 17 | 60 | 18.6 | 47.9% |
| bpi17-before (loan applications) | 12,121 | 166,547 | 18 | 103 | 20.2 | 56.4% |
| bpi17-after (loan applications) | 14,066 | 192,723 | 18 | 119 | 21.9 | 54.7% |

## Results

**RQ1.** Share of the recommendations that the method expects to improve each KPI, and share of those for which the
simulation confirms the improvement ("effective").

| Log | Recommendations | Expected to improve: outcome / time / both | Effective: outcome / time / both |
|---|---:|---|---|
| BAC | 2,293 | 81.9% / 74.5% / 56.8% | 54.5% / 56.7% / 34.7% |
| BPIC2012 | 978 | 61.9% / 85.2% / 50.2% | 81.0% / 76.2% / 60.3% |
| bpi17-before | 1,436 | 90.3% / 95.4% / 85.7% | 77.6% / 77.0% / 63.6% |
| bpi17-after | 2,345 | 76.7% / 93.8% / 70.6% | 69.0% / 69.7% / 56.4% |

**RQ2.** Average gain in simulation of the recommendations expected to improve each KPI, including those whose
improvement does not occur.

| Log | Outcome gain (percentage points) | Time reduction (days) |
|---|---:|---:|
| BAC | 1.3 | 1.23 |
| BPIC2012 | 22.4 | 3.35 |
| bpi17-before | 20.3 | 3.90 |
| bpi17-after | 16.8 | 3.24 |

In the loan logs, when the method expects a KPI to improve, the improvement occurs for 69% to 81% of the
recommendations, and following them raises the share of positive cases by 17 to 22 points or shortens the case by
3.2 to 3.9 days. In BAC the gains are small because most recommendations are the step the case would take anyway:
the running cases stand in states with an almost fixed next activity. Most running cases receive a single
recommendation in these logs, so the evaluation says little about the choice among several alternatives.

![Predicted vs simulated effect of the recommendations](docs/images/predicted_vs_simulated_example.png)

*A running case of bpi17-before: the recommendations (colored) and the baseline (black) as estimated by the models
(left) and as simulated (right), with their 95% intervals.*

## Repository structure

```
src/                     library, one package per step of the pipeline
  common/                paths.py (every path of the project), config.py (case studies, features, settings)
  log_preparation/       step 0      preprocessing/      step 1      predictive_models/  step 2
  recommender/           step 3      simulation/         step 4      evaluation/         step 5
  figures/               step 6
  prosit/                the ProSiT simulator
  start_time_estimator/  the start-time estimation of Vinci et al.
pipeline/<step>/         the scripts of the pipeline, in execution order
experiments/             supporting experiments (time target, confidence-filter sweep, fully simulated log, Split Miner)
data/raw/<log>/          original event logs
outputs/<step>/<log>/    everything the scripts write (outputs/experiments/<name>/ for the experiments)
docs/images/             figures of this README
```

Every script reads and writes through `src/common/paths.py`; setting the environment variable `THESIS_OUTPUTS=<folder>`
moves the whole `outputs/` folder (e.g. to run a step on a copy of its inputs).

## Installation

Two conda environments are used, both with Python 3.12: one for everything, and one only for the start-time
estimation (step 0c), which needs Prosimos.

```bash
conda env create -f environment.yml              # creates "prescriptive-pm"
conda env create -f environment-start-time.yml   # creates "start-time-estimation" (only for step 0c)
```

The same packages are listed in `requirements.txt` and `requirements-start-time.txt` for pip. Graphviz's `dot`
executable is needed to render the Petri nets.

The scripts import the packages of `src/`, so `src/` must be on the Python path. Either set
`PYTHONPATH=<repository>/src`, or add once a file `src.pth` with the absolute path of `src/` to the environment's
`site-packages` (`python -c "import site; print(site.getsitepackages())"` prints where it is). Every script is run from
the repository root.

## Data

- **BPIC2012** and **BPIC2017** were published for the Business Process Intelligence Challenge (4TU.ResearchData,
  [doi:10.4121/uuid:3926db30-f712-4394-aebc-75976070e91f](https://doi.org/10.4121/uuid:3926db30-f712-4394-aebc-75976070e91f)
  and [doi:10.4121/uuid:5f3067df-f10b-45da-b98b-86ae4c7a310b](https://doi.org/10.4121/uuid:5f3067df-f10b-45da-b98b-86ae4c7a310b)).
  BPIC2017 contains a concept drift, so it is split into bpi17-before (cases before week 22) and bpi17-after (cases
  after week 28). In both, the `W_` work items are removed and only the `A_` and `O_` events are kept.
- **BAC** (bank account closure) records a process of a banking institution and is not publicly available.
- **BPI12_sim** is a fully simulated training log of BPIC2012, generated by `experiments/fully_simulated_bpi12/` to
  check the simulator on whole cases.

## Running the pipeline

The pipeline has two branches that meet at step 4b: the predictive one (steps 1-3) and the simulator (steps 0b, 4a).
Each command below is for one log; `--case_study` accepts `BAC`, `BPI12`, `bpi17_before`, `bpi17_after`.

```bash
# 0. Log preparation (0a and 0c only for the BPIC logs)
python pipeline/0_log_preparation/0a_filter_W_activities.py         # remove the W_ events
python pipeline/0_log_preparation/0b_discover_petri_net.py          # fitness-1 Petri nets
conda run -n start-time-estimation python -s pipeline/0_log_preparation/0c_estimate_start_times.py

# 1. Preprocessing: train/test split, features, targets
python pipeline/1_preprocessing/1_preprocessing.py --case_study BAC

# 2. Predictive models (Optuna, 80 trials per model) and their evaluation
python pipeline/2_predictive_models/2a_train_models.py
python pipeline/2_predictive_models/2b_evaluate_models.py

# 3. Recommendations
python pipeline/3_recommendations/3a_recommend.py --case_study BAC --window_size 5 --k 5 --gamma_cls 0.5 --gamma_reg 0.5
python pipeline/3_recommendations/3b_summarise_recommendations.py

# 4. Simulator and simulations
python pipeline/4_simulation/4a_discover_simulator.py --case_study BAC
python pipeline/4_simulation/4b_simulate.py --case_study BAC --n_sim 10 --k 5
python pipeline/4_simulation/4c_validate_baseline.py                # baseline runs vs the real cases
python pipeline/4_simulation/4d_simulator_vs_ground_truth.py

# 5. Evaluation (RQ1 and RQ2)
python pipeline/5_evaluation/5a_build_evaluation_tables.py
python pipeline/5_evaluation/5b_agreement.py --x 5 --y 10
python pipeline/5_evaluation/5c_default_vs_new.py

# 6. Figures
python pipeline/6_figures/6a_plot_pareto_front.py
python pipeline/6_figures/6b_plot_case_comparison.py --case_study BPI12 --list_candidates 8
python pipeline/6_figures/6b_plot_case_comparison.py --case_study BPI12 --case_ids 199014,206147
```

Every script has a `--help`. Notes:

- Step 3 iterates over Python sets, so the order of the *k* recommendations of a case can change between runs (the
  set of recommended pairs does not). Set `PYTHONHASHSEED=0` for runs that are identical bit for bit.
- Step 4b only reads the simulation parameters cached by 4a; `4b_simulate.py --summary_only` rebuilds the summary of
  the simulations from the results on disk.
- The experiments are in `experiments/`; each script documents what it tests.

## References

- N.-D. Le, A. Buliga, M. Ronzani, A. Padella, M. de Leoni. *Balancing KPIs through Multi-Objective Prescriptive
  Process Analytics.* CAiSE 2026, LNCS, pp. 98-115. [doi:10.1007/978-3-032-28110-4_6](https://doi.org/10.1007/978-3-032-28110-4_6)
- F. Vinci, G. Park, W. M. P. van der Aalst, M. de Leoni. *ProSiT: A Tool for Interactive and Transparent Process
  Simulations.* ICSOC 2025, Demonstration Track.
- F. Vinci, D. Aloini, E. Benevento, A. Stefanini, F. Zen, M. de Leoni. *Improving Organizational Processes in
  Healthcare through Simulation-Driven Resource Allocation: Methodology and Real-World Case Study.* Artificial
  Intelligence in Medicine 176 (2026). [doi:10.1016/j.artmed.2026.103391](https://doi.org/10.1016/j.artmed.2026.103391)
- L. Prokhorenkova, G. Gusev, A. Vorobev, A. V. Dorogush, A. Gulin. *CatBoost: Unbiased Boosting with Categorical
  Features.* NeurIPS 2018.
- B. van Dongen. *BPI Challenge 2012* and *BPI Challenge 2017.* 4TU.ResearchData.

## License

This project is licensed under the GNU Affero General Public License v3.0 (see [LICENSE](LICENSE)), the same license
as [pm4py](https://github.com/process-intelligence-solutions/pm4py), on which it relies.

Third-party code included in the repository keeps its own terms:

- `src/prosit/` is adapted from [ProSiT](https://github.com/franvinci/prosit) by Francesco Vinci, released under the
  MIT License (see [src/prosit/LICENSE](src/prosit/LICENSE)).
- `src/start_time_estimator/` is adapted from
  [StartTimestampEstimator](https://github.com/Franc3sc4/StartTimestampEstimator) by Francesco Vinci, whose repository
  does not specify a license.
