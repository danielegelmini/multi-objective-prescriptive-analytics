#!/usr/bin/env python3
"""
discover_split_miner.py
=======================

Discovers a Petri net with the Split Miner algorithm for every case study, from its final event log
(paths.final_log: `outputs/0_log_preparation/<dataset>/log_<dataset>.xes`, or `data/raw/BAC/log_BAC.xes`; the
full log, not just the training split). Optuna (Bayesian optimization) is used to find the (epsilon, eta)
combination that maximizes the F-score (harmonic mean of alignment-based fitness and precision).

For every case study it saves, in `outputs/experiments/split_miner_discovery/<dataset>/` (overwriting any
previous net with the same name):
    - petri_net_bestfscore_<dataset>.pnml   -> the discovered Petri net (PNML format)
    - petri_net_bestfscore_<dataset>.jpg    -> a rendered image of the Petri net

and records the net's quality (alignment-based fitness, share of perfectly fitting traces, precision, F-score,
epsilon/eta, size) as one row of `outputs/experiments/split_miner_discovery/petri_net_quality.csv`, replacing
that dataset's previous row.

Since 2026-10-09 the simulations of step 4 do NOT use this net but the fitness-1 net of
pipeline/0_log_preparation/0b_discover_petri_net.py (petri_net_fitness1_<dataset>.pnml), on which every
recommendation seen in the log can be applied; this best-F-score net stays available with
`4a_discover_simulator.py --petri_net bestfscore` and `4b_simulate.py --petri_net bestfscore`.
The two discovery scripts are independent: the helpers they share are in src/log_preparation/discovery.py.

Usage (from the repository root; slow: 30 trials with alignments)
-----
    python experiments/split_miner_discovery/discover_split_miner.py
    python experiments/split_miner_discovery/discover_split_miner.py --case_studies BAC --n-trials 50
    python experiments/split_miner_discovery/discover_split_miner.py log1.xes log2.xes ...
        -> (optional) explicitly process only the given XES files (outputs next to each file)
"""

import argparse
import os
import warnings
from datetime import datetime
from pathlib import Path

import optuna
import pm4py
from pm4py.algo.discovery.split_miner import algorithm as split_miner
from pm4py.algo.discovery.split_miner.variants import classic as split_miner_classic

from common import config, paths
from log_preparation.discovery import load_event_log, save_petri_net_image, save_quality_row

DEFAULT_CASE_STUDIES = ",".join(config.DEFAULT_CASE_STUDIES)

# ---------------------------------------------------------------------------
# Split Miner discovery + evaluation
# ---------------------------------------------------------------------------


def discover_petri_net(log, epsilon: float, eta: float):
    """Run Split Miner (classic variant) with the given hyperparameters and
    return (net, im, fm).

    IMPORTANT: pm4py's split_miner.algorithm.apply() does NOT accept
    `epsilon`/`eta` as keyword arguments, and its `parameters` dict does NOT
    use the plain strings "epsilon"/"eta" as keys — it expects the specific
    enum members `classic.Parameters.EPSILON` / `classic.Parameters.ETA`
    (whose actual string values are "split_miner_epsilon" /
    "split_miner_eta"). Passing the wrong keys is silently ignored by pm4py
    and the algorithm falls back to its internal defaults — which is why an
    earlier version of this script always produced identical fitness/
    precision regardless of the epsilon/eta values being tried.
    """
    parameters = {
        split_miner_classic.Parameters.EPSILON: epsilon,
        split_miner_classic.Parameters.ETA: eta,
    }
    bpmn_model = split_miner.apply(
        log, parameters=parameters, variant=split_miner.Variants.CLASSIC
    )

    net, initial_marking, final_marking = pm4py.convert_to_petri_net(bpmn_model)
    return net, initial_marking, final_marking


def evaluate_petri_net(log, net, initial_marking, final_marking):
    """Compute (fitness, precision, fitting_traces_pct) using alignment-based metrics.

    fitting_traces_pct is the percentage of traces the net replays with no deviation at all.
    """
    fitness_res = pm4py.fitness_alignments(log, net, initial_marking, final_marking)
    fitness = fitness_res.get("log_fitness", fitness_res.get("averageFitness", 0.0))
    fitting_traces_pct = fitness_res.get("percentage_of_fitting_traces", float("nan"))
    precision = pm4py.precision_alignments(log, net, initial_marking, final_marking)
    return fitness, precision, fitting_traces_pct


# ---------------------------------------------------------------------------
# Optuna hyperparameter optimization
# ---------------------------------------------------------------------------


def optimize_hyperparameters(log, n_trials: int, dataset_name: str):
    """Search for the (epsilon, eta) pair that maximizes the F-score."""

    def objective(trial):
        eps = trial.suggest_float("epsilon", 0.0, 1.0, step=0.1)
        eta = trial.suggest_float("eta", 0.0, 1.0, step=0.1)

        try:
            net, im, fm = discover_petri_net(log, eps, eta)
            fitness, precision, fitting_traces_pct = evaluate_petri_net(log, net, im, fm)
            print(f"  [Trial] epsilon={eps:.1f}, eta={eta:.1f} | Fitness={fitness:.4f}, Precision={precision:.4f}, F-score={2 * (fitness * precision) / (fitness + precision) if fitness + precision > 0 else 0.0:.4f}")
        except Exception as exc:
            print(f"  [!] Trial with epsilon={eps:.1f}, eta={eta:.1f} failed "
                  f"({type(exc).__name__}: {exc}). Scoring as 0.0.")
            trial.set_user_attr("fitness", 0.0)
            trial.set_user_attr("precision", 0.0)
            trial.set_user_attr("fitting_traces_pct", 0.0)
            trial.set_user_attr("failed", True)
            return 0.0

        trial.set_user_attr("fitness", fitness)
        trial.set_user_attr("precision", precision)
        trial.set_user_attr("fitting_traces_pct", fitting_traces_pct)

        if fitness + precision == 0:
            return 0.0
        return 2 * (fitness * precision) / (fitness + precision)

    print(f"  [...] Running Optuna hyperparameter search for '{dataset_name}' "
          f"({n_trials} trials)...")
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)

    best_eps = study.best_params["epsilon"]
    best_eta = study.best_params["eta"]
    best_fitness = study.best_trial.user_attrs["fitness"]
    best_precision = study.best_trial.user_attrs["precision"]
    best_f_score = study.best_value

    print(f"  [✓] Best hyperparameters: epsilon={best_eps:.1f}, eta={best_eta:.1f}")
    print(f"  [✓] Fitness={best_fitness:.4f}  Precision={best_precision:.4f}  "
          f"F-score={best_f_score:.4f}")

    best_metrics = {
        "fitness": best_fitness,
        "fitting_traces_pct": study.best_trial.user_attrs["fitting_traces_pct"],
        "precision": best_precision,
        "f_score": best_f_score,
    }
    return best_eps, best_eta, best_metrics


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


def process_log_file(xes_path: str, n_trials: int, dataset_name: str = None):
    xes_path = Path(xes_path)
    # For the case studies, use the case-study name (e.g. "BAC") so that files aren't all named
    # "petri_net_bestfscore_log_<dataset>.*". For explicitly-passed files, fall back to the file stem
    # and save the results next to the input file.
    if dataset_name is None:
        dataset_name = xes_path.stem
        output_dir = xes_path.parent
        quality_csv = output_dir / "petri_net_quality.csv"
    else:
        output_dir = paths.split_miner_dir(dataset_name)
        quality_csv = paths.petri_net_quality_csv("bestfscore")

    print(f"=== Processing '{dataset_name}' ({xes_path}) ===")
    log = load_event_log(str(xes_path))

    best_eps, best_eta, best_metrics = optimize_hyperparameters(log, n_trials, dataset_name)

    print("  [...] Generating final Petri net with the best hyperparameters...")
    net, initial_marking, final_marking = discover_petri_net(log, best_eps, best_eta)

    paths.ensure_dir(output_dir)
    pnml_path = output_dir / f"petri_net_bestfscore_{dataset_name}.pnml"
    jpg_path = output_dir / f"petri_net_bestfscore_{dataset_name}.jpg"

    pm4py.write_pnml(net, initial_marking, final_marking, str(pnml_path))
    save_petri_net_image(net, initial_marking, final_marking, jpg_path)

    print(f"  [✓] Saved: {pnml_path}")
    print(f"  [✓] Saved: {jpg_path}")

    # The metrics are the best trial's: Split Miner is deterministic, so the final net
    # rediscovered above with the same (epsilon, eta) is that trial's net.
    n_silent = sum(t.label is None for t in net.transitions)
    save_quality_row(quality_csv, {
        "dataset": dataset_name,
        "net": "bestfscore",
        "miner": "split_miner",
        "metric": "alignments",
        "epsilon": best_eps,
        "eta": best_eta,
        "fitness": best_metrics["fitness"],
        "fitting_traces_pct": best_metrics["fitting_traces_pct"],
        "precision": best_metrics["precision"],
        "f_score": best_metrics["f_score"],
        "n_places": len(net.places),
        "n_visible_transitions": len(net.transitions) - n_silent,
        "n_silent_transitions": n_silent,
        # pm4py.read_xes returns a DataFrame in pm4py 2.x, an EventLog in older versions
        "n_traces": log["case:concept:name"].nunique() if hasattr(log, "columns") else len(log),
        "pnml": str(pnml_path.relative_to(paths.ROOT)) if paths.ROOT in pnml_path.parents else str(pnml_path),
        "discovered_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    })
    print()


def main():
    parser = argparse.ArgumentParser(
        description="Discover a Petri net (Split Miner) for each case study, "
                    "using Optuna to optimize epsilon/eta hyperparameters, from its final event log."
    )
    parser.add_argument(
        "logs",
        nargs="*",
        help="(Optional) explicit XES log file(s) to process instead of the case studies' final logs.",
    )
    parser.add_argument("--case_studies", default=DEFAULT_CASE_STUDIES,
                        help=f"Comma-separated case studies (default: {DEFAULT_CASE_STUDIES}).")
    parser.add_argument(
        "--n-trials",
        type=int,
        default=30,
        help="Number of Optuna trials per log (default: 30).",
    )
    args = parser.parse_args()

    os.environ.pop("GV_FILE_PATH", None)
    warnings.filterwarnings("ignore")
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    if args.logs:
        # Explicit files passed on the command line: (dataset_name=None, path)
        jobs = [(None, Path(p)) for p in args.logs]
    else:
        jobs = [(cs, paths.final_log(cs)) for cs in (c.strip() for c in args.case_studies.split(",")) if cs]

    for dataset_name, xes_path in jobs:
        if not xes_path.exists():
            print(f"File not found, skipping: {xes_path}")
            continue
        process_log_file(str(xes_path), args.n_trials, dataset_name=dataset_name)

    print("Done.")


if __name__ == "__main__":
    main()
