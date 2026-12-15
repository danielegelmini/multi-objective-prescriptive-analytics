# Multi-objective prescriptive process monitoring with simulation-based evaluation

Code of the master's thesis. The pipeline recommends, for every running case of an event log, the next
(activity, resource) pair on the Pareto front of two predicted KPIs (outcome probability, remaining time), and
evaluates the recommendations with a discrete-event simulator (ProSiT) discovered from the same log.

## Layout

```
src/                        library, one package per step (imported by every script)
  common/                   paths.py (every path of the project), config.py (case studies, columns, features, ...)
  log_preparation/          step 0      preprocessing/     step 1      predictive_models/  step 2
  recommender/              step 3      simulation/        step 4      evaluation/         step 5
  figures/                  step 6      prosit/            simulator   start_time_estimator/  Vinci et al.
pipeline/<step>/            the scripts of the pipeline, in execution order
experiments/                concluded experiments and supporting analyses
checks/                     manual checks
data/raw/<cs>/              original event logs (read only)
outputs/<step>/<cs>/        everything the scripts write (outputs/experiments/<name>/ for the experiments)
```

The LaTeX sources of the thesis and of the presentations are outside this repository, in `../Tesi/latex/`.

Case studies (`<cs>`): BAC, BPI12, bpi17_before, bpi17_after (the four of the thesis) and BPI12_sim (fully simulated
training log of BPI12, see `experiments/fully_simulated_bpi12/`).

## Setup

Conda environments: `fbk_thesis_env` (everything) and `prosimos_env` (only step 0c). Every script is run from the
repository root and imports from `src/`, which must be on the Python path. Once per environment, put a file
`tesi_src.pth` containing the absolute path of `src/` (one line) in the environment's `site-packages`:

```
<python of the env> -c "import site; print(site.getsitepackages())"     # where site-packages is
```

(Alternative without touching the environments: `set PYTHONPATH=<repository>\src` before running.)
For VS Code, add `"python.analysis.extraPaths": ["src"]` to `.vscode/settings.json` (otherwise the imports from
`src/` are underlined as unresolved, although they work).

`THESIS_OUTPUTS=<folder>` moves the whole `outputs/` folder, e.g. to run a step on a copy of its inputs.

## Order of execution

Two independent branches, the predictive one (steps 1-3) and the simulator (steps 0b, 4a), meet at step 4b.

```
# --- 0. Log preparation (0a and 0c only for BPI12, bpi17_before, bpi17_after)
python pipeline/0_log_preparation/0a_filter_W_activities.py          # log without W_ activities
python pipeline/0_log_preparation/0b_discover_petri_net.py           # fitness-1 Petri nets, all case studies
C:\Users\Utente\.conda\envs\prosimos_env\python.exe -s pipeline/0_log_preparation/0c_estimate_start_times.py

# --- 1. Preprocessing (train/test, features, target; t_split is computed and printed)
python pipeline/1_preprocessing/1_preprocessing.py --case_study BAC   # idem BPI12, bpi17_before, bpi17_after

# --- 2. Predictive models
python pipeline/2_predictive_models/2a_train_models.py
python pipeline/2_predictive_models/2a_train_models.py --targets label --case_studies "BAC,BPI12,bpi17_before,bpi17_after"
python pipeline/2_predictive_models/2b_evaluate_models.py           # MAE, uncertainty, comparison with DIEM

# --- 3. Recommendations
python pipeline/3_recommendations/3a_recommend.py --case_study BAC --window_size 5 --k 5 --gamma_cls 0.5 --gamma_reg 0.5 --rebuild-cache
python pipeline/3_recommendations/3b_summarise_recommendations.py   # test cases with a recommendation per rank

# --- 4. Simulator and simulations
python pipeline/4_simulation/4a_discover_simulator.py --case_study BAC --force_rediscover
python pipeline/4_simulation/4b_simulate.py --case_study BAC --n_sim 10 --k 5
python pipeline/4_simulation/4c_validate_baseline.py                # baseline runs vs the real test cases
python pipeline/4_simulation/4d_simulator_vs_ground_truth.py        # needs 5a

# --- 5. Evaluation
python pipeline/5_evaluation/5a_build_evaluation_tables.py --case_studies "BAC,BPI12,bpi17_before,bpi17_after"
python pipeline/5_evaluation/5b_agreement.py --x 5 --y 10           # RQ1/RQ2 tables of the thesis
python pipeline/5_evaluation/5c_default_vs_new.py

# --- 6. Figures
python pipeline/6_figures/6a_plot_pareto_front.py --k 5 --gamma_cls 0.5 --gamma_reg 0.5
python pipeline/6_figures/6b_plot_case_comparison.py --case_study BAC --list_candidates 8
python pipeline/6_figures/6b_plot_case_comparison.py --case_study BAC --case_ids 20191002825,20191007560,20191007587,20191008566,20191012606
python pipeline/6_figures/6b_plot_case_comparison.py --case_study BPI12 --case_ids 199014,206147,207266,207440,207674,209087
python pipeline/6_figures/6b_plot_case_comparison.py --case_study bpi17_before --case_ids Application_209668210,Application_240232555,Application_357958889,Application_505298319,Application_569667899,Application_997160076
python pipeline/6_figures/6b_plot_case_comparison.py --case_study bpi17_after --case_ids Application_1003146166,Application_1356606116,Application_1438619325,Application_1621901239,Application_413226186,Application_681547497
```

### Notes on the options

- **Step 2.** Since 2026-10-12 the time model learns the remaining time in seconds (sigmoid_mm removed; errors shown
  in days); since 2026-10-13 `time_target_transform = "log1p_days"`: the model learns log(1 + seconds/86400) and the
  predictions go back to seconds with the log-normal truncated at the maximum remaining time of the training set.
  The settings are `TRAINING_PARAMS` in `src/common/config.py`.
- **Step 3.** Since 2026-10-08 the candidates exclude the activities that, after the current window (last 5
  activities), appear in less than 1% of the training cases (`--min_next_share 0.01`, default; 0 = all), and since
  2026-10-21 the resources below 5% (`--min_res_share 0.05`). Same options in `6a_plot_pareto_front.py` and
  `experiments/confidence_filter/sweep.py`. `--rebuild-cache` is needed only when `train_data.csv` changes (the
  transition system depends only on it).
- **Step 4a.** Since 2026-10-09 the simulated net is the fitness-1 one (`petri_net_fitness1_<cs>.pnml`): every
  recommendation seen in the log is applicable. The best-F-score Split Miner net stays available with
  `--petri_net bestfscore` (in 4a and 4b). Each net has its own parameters cache. 4b never discovers: run 4a first.
- **Step 4b.** Since 2026-10-07 (setting B, default) the decision is taken right after the last activity COMPLETED
  before t_split, i.e. with the same information as the recommender, and the simulator continues from there with no
  constraint: t_split only selects the test prefixes. Alternatives:
  - `--decision_at_split`: decision at t_split; idle cases restart after t_split, cases with an activity in
    progress start the next event before t_split and end it after;
  - `--complete_running_activities`: behaviour before 2026-10-07 (decision at t_split and activities in progress
    completed first, with their real activity, start and resource).

  Every run also writes `outputs/4_simulation/<cs>/simulation_summary.txt` (simulated cases, recommendations not
  applicable); to rebuild it from the results on disk without simulating: `4b_simulate.py --case_study BAC --k 5 --summary_only`.
- **Step 5b.** For every KPI, both, the good points (thresholds x / y) and the formula E_p{E_r[...]}, on three
  selections: A all the recommended points, C only the good points, D per prefix the good point closest to the
  ideal (the main recommendation; column `main_recommendation` of `outputs/5_evaluation/<cs>/exhaustive_agreement_points.csv`).
  With BPI12_sim: `--case_studies "BAC,BPI12,bpi17_before,bpi17_after,BPI12_sim"`.
- **Step 6.** Each figure script first deletes ITS old figures of that case study (`--keep_old` to keep them): put
  all the cases in one `--case_ids`. `6b --list_candidates N` lists the cases with every recommended rank (at least
  `--min_ranks`, default 2) simulated, ordered by how separated their points are.

## Experiments

```
# Fully simulated training log of BPI12 (after steps 1 and 4a of BPI12), then the pipeline on BPI12_sim
python experiments/fully_simulated_bpi12/generate_simulated_training_set.py --source_case_study BPI12 --target_case_study BPI12_sim --max_depth_tree 3 --force_rediscover
python pipeline/0_log_preparation/0b_discover_petri_net.py --case_studies BPI12_sim
python pipeline/2_predictive_models/2a_train_models.py --case_studies BPI12_sim
python pipeline/3_recommendations/3a_recommend.py --case_study BPI12_sim --window_size 5 --k 5 --gamma_cls 0.5 --gamma_reg 0.5 --rebuild-cache
python pipeline/4_simulation/4a_discover_simulator.py --case_study BPI12_sim --force_rediscover
python pipeline/4_simulation/4b_simulate.py --case_study BPI12_sim --n_sim 10 --k 5
python pipeline/5_evaluation/5a_build_evaluation_tables.py --case_studies BPI12_sim
python experiments/fully_simulated_bpi12/validate_simulated_log.py
python experiments/fully_simulated_bpi12/compare_bpi12_vs_bpi12sim.py
python experiments/fully_simulated_bpi12/plot_real_vs_sim_approach.py --case_study BPI12 --sim_case_study BPI12_sim

# Time target: seconds vs log(1+seconds) vs log(1+days) (time regressor only; models in
# outputs/experiments/time_target_comparison/, production models untouched). Long.
python experiments/time_target_comparison/compare_time_target.py
python experiments/time_target_comparison/compare_time_target.py --truncation_only   # no training

# Effect of the confidence-filter threshold gamma (~15 min)
python experiments/confidence_filter/sweep.py --gammas "0,0.5,0.6,0.7,0.8"

# Best-F-score Split Miner nets (slow: 30 trials with alignments)
python experiments/split_miner_discovery/discover_split_miner.py
```

## Checks

```
python checks/inspect_simulated_traces.py --case_study BAC --validate    # every simulated continuation follows its recommendation
python checks/inspect_simulated_traces.py --case_study BAC --n_cases 5   # real vs simulated continuations, case by case
```
