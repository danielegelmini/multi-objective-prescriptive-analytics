#!/usr/bin/env python3
"""
validate_simulated_log.py

Validates the FULLY SIMULATED dataset (an entire training set simulated from scratch by
generate_simulated_training_set.py, e.g. BPI12_sim) against the real log of its source case study: outcome rate
and trace-duration distribution, real vs simulated. A different comparison from the baseline one of
pipeline/4_simulation/4c_validate_baseline.py: the baseline runs replay each real case's own PREFIX and simulate
only its continuation, while the fully simulated dataset has no real prefix at all, every trace is generated from
the arrival process onward. Both answer "does simulated data look like the real log", just for two different
generation modes. (Until 2026-11-27 these were the sim_full_* columns of the baseline validation table.)

For each source case study it looks for a case study named "<case_study>_sim" (the project's naming convention)
with a train_data.csv; the others are skipped.

Writes outputs/experiments/fully_simulated_bpi12/simulated_log_vs_real.csv.

Usage (from the repository root):
    python experiments/fully_simulated_bpi12/validate_simulated_log.py
    python experiments/fully_simulated_bpi12/validate_simulated_log.py --case_studies BPI12
"""
import argparse

import pandas as pd

from common import config, paths
from common.config import activity_column_name, case_id_name, end_date_name, resource_column_name, start_date_name
from evaluation.simulation_results import getting_remaining_time, status_encoding
from preprocessing.pre_processing_functions import convert_dtypes_bpi12
from simulation.validation import case_level_stats, load_real_log, summarize_stats

FULLY_SIMULATED_SUFFIX = "_sim"
TRAIN_DATA_FILENAME = "train_data.csv"


def load_fully_simulated_log(sim_case_study: str, encoded_activity) -> pd.DataFrame:
    """Load a fully-simulated dataset built from scratch by generate_simulated_training_set.py (one flat CSV, not
    n_sim separate runs like the baseline: every trace is generated from the arrival process onward, no real prefix).

    Reads train_data.csv, NOT simulated_event_log.csv: the latter is the raw simulation output BEFORE the
    '>3 events' filter and the trim back to the target training size (see --oversample), so its trace count doesn't
    match anything meaningful on its own. train_data.csv is that same simulated log already trimmed to exactly the
    real training set's trace count -- the comparison this function feeds is only meaningful against that count.
    train_data.csv still carries every raw event column (case id, activity, timestamps, resource) needed here, just
    with extra engineered feature columns alongside them, which are simply not selected below.
    """
    sim_log_path = paths.preprocessing_dir(sim_case_study) / TRAIN_DATA_FILENAME
    if not sim_log_path.exists():
        raise FileNotFoundError(f"Fully-simulated training set not found: {sim_log_path}")

    sim = pd.read_csv(sim_log_path, dtype={case_id_name: str})
    if sim_case_study in config.BPI12_DTYPES_CASE_STUDIES:
        sim = convert_dtypes_bpi12(sim, "simulation")
    sim = sim[[case_id_name, start_date_name, end_date_name,
                activity_column_name, resource_column_name]]
    sim = getting_remaining_time(sim, case_id_name, end_date_name)  # also parses timestamps
    sim = status_encoding(sim, sim_case_study, encoded_activity)
    return sim


def compare_case_study(case_study: str) -> dict:
    encoded_activity = config.OUTCOME_ACTIVITY.get(case_study)
    sim_case_study = case_study + FULLY_SIMULATED_SUFFIX
    sim_full_df = load_fully_simulated_log(sim_case_study, config.OUTCOME_ACTIVITY.get(sim_case_study, encoded_activity))

    print("  Loading entire real log dataset...")
    real_stats = case_level_stats(load_real_log(case_study, encoded_activity))
    result = {"case_study": case_study}
    result.update(summarize_stats(real_stats, "real"))
    result.update(summarize_stats(case_level_stats(sim_full_df), "sim_full"))
    return result


def main():
    parser = argparse.ArgumentParser(description="Fully simulated training log vs the real log.")
    parser.add_argument("--case_studies", default=",".join(config.DEFAULT_CASE_STUDIES),
                        help="Source case studies; only those with a <case_study>_sim are compared.")
    parser.add_argument("--out_csv", type=str,
                        default=str(paths.experiment_dir("fully_simulated_bpi12") / "simulated_log_vs_real.csv"))
    args = parser.parse_args()

    print("\n" + "=" * 70)
    print("DATASET TOTALMENTE SIMULATO vs LOG REALE")
    print("=" * 70)
    results = []
    for case_study in [c.strip() for c in args.case_studies.split(",") if c.strip()]:
        print(f"\n=== {case_study} vs {case_study}{FULLY_SIMULATED_SUFFIX} ===")
        try:
            res = compare_case_study(case_study)
        except FileNotFoundError as e:
            print(f"  [no fully-simulated counterpart] {e}")
            continue
        results.append(res)
        print(
            f"  Real:            n={res['real_n_traces']:5d}  "
            f"%positive={res['real_pct_positive']:.1f}%  "
            f"duration(days) mean={res['real_mean_duration_days']:.2f} "
            f"median={res['real_median_duration_days']:.2f} "
            f"std={res['real_std_duration_days']:.2f}"
        )
        print(
            f"  Fully simulated: n={res['sim_full_n_traces']:5d}  "
            f"%positive={res['sim_full_pct_positive']:.1f}%  "
            f"duration(days) mean={res['sim_full_mean_duration_days']:.2f} "
            f"median={res['sim_full_median_duration_days']:.2f} "
            f"std={res['sim_full_std_duration_days']:.2f}"
        )
        gap_pct_full = res['sim_full_pct_positive'] - res['real_pct_positive']
        gap_dur_full = res['sim_full_mean_duration_days'] - res['real_mean_duration_days']
        print(f"  --> gap: %positive {gap_pct_full:+.1f} pt | mean duration {gap_dur_full:+.2f} days")

    if not results:
        print("No fully simulated dataset found.")
        return
    df = pd.DataFrame(results)
    paths.ensure_dir(paths.experiment_dir("fully_simulated_bpi12"))
    df.to_csv(args.out_csv, index=False)
    print(f"\nSaved {args.out_csv}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
