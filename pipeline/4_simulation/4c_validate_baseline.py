#!/usr/bin/env python3
"""
4c_validate_baseline.py

Validates the ProSiT simulator's BASELINE runs against the REAL traces of the
SAME test cases (the cases running at t_split, whose prefixes the baseline
continues), in the spirit of the paper's own simulator-validation methodology
(Table 2: rate of positive outcome, real vs simulated log; Figure 5:
trace-duration distributions). The baseline only ever simulates test cases, so
comparing it with the whole real log would mix two different populations: test
cases are, by construction, the ones still running at t_split, and their outcome
and duration distributions differ from the log-wide ones. The whole-log figures
are still reported (real_* columns) as context.

No delta_CO / delta_RT computation here on purpose: this script answers a
single question -- "does the baseline simulation reproduce what really
happened for these cases, or not?" -- so we can tell whether the negative
deltas come from the simulator itself or from something upstream
(recommendation injection, indexing, alignment...).

The FULLY SIMULATED dataset (an entire training set simulated from scratch, BPI12_sim) is validated against the
real log by experiments/fully_simulated_bpi12/validate_simulated_log.py (before 2026-11-27 the sim_full_* columns
of this table).

Writes outputs/4_simulation/baseline_vs_real_validation.csv.

Usage (from the repository root):
    python pipeline/4_simulation/4c_validate_baseline.py --n_sim 10
    python pipeline/4_simulation/4c_validate_baseline.py --case_study BAC   # single case study
"""

import argparse

import pandas as pd

from common import config, paths
from common.config import case_id_name, start_date_name
from preprocessing.train_test_split import load_split_time
from simulation.validation import (
    case_level_stats,
    load_baseline_sim,
    load_real_log,
    load_test_case_ids,
    summarize_stats,
)

CASE_STUDIES = ["BAC", "BPI12", "bpi17_after", "bpi17_before"]
TEST_LOG_FILENAME = "test_log.csv"

AGE_BINS = [0, 7, 14, 21, 28, float("inf")]
AGE_LABELS = ["0-7d", "7-14d", "14-21d", "21-28d", ">28d"]


def by_case_age(case_study: str, real_test_stats: pd.DataFrame, sim_stats: pd.DataFrame) -> dict:
    """Positive rate and median remaining days after the split, real vs baseline, for test cases
    grouped by their age at the split (days since their first event). The simulator's main
    failure mode was ignoring how long a case had already been open, which only shows up here."""
    split_time = load_split_time(case_study)
    split_time = pd.Timestamp(split_time).tz_convert("UTC") if pd.Timestamp(split_time).tzinfo else pd.Timestamp(split_time).tz_localize("UTC")
    prefix = pd.read_csv(paths.preprocessing_dir(case_study) / TEST_LOG_FILENAME, usecols=[case_id_name, start_date_name], dtype={case_id_name: str})
    first_start = pd.to_datetime(prefix[start_date_name], format="mixed", utc=True).groupby(prefix[case_id_name]).min()
    age_bin = pd.cut((split_time - first_start).dt.total_seconds() / 86400, AGE_BINS, labels=AGE_LABELS)

    out = {}
    sim = sim_stats.copy()
    sim.index = [str(i).rsplit("_", 1)[0] for i in sim.index]  # "<case>_<run>" -> "<case>"
    print("  By case age at the split:      " + "  ".join(f"{b:>15s}" for b in AGE_LABELS))
    for label, stats in (("real_test", real_test_stats), ("sim_baseline", sim)):
        groups = stats.assign(age=age_bin.reindex(stats.index).values,
                              remaining=(stats["end"] - split_time).dt.total_seconds() / 86400).groupby("age", observed=False)
        pos, rem = groups["status"].mean() * 100, groups["remaining"].median()
        print(f"    {label:13s} %pos / rem.days  " + "  ".join(f"{pos.get(b, float('nan')):5.1f}% /{rem.get(b, float('nan')):5.1f}d" for b in AGE_LABELS))
        for b in AGE_LABELS:
            out[f"{label}_pct_positive_age_{b}"] = pos.get(b)
            out[f"{label}_median_remaining_days_age_{b}"] = rem.get(b)
    return out


def compare_case_study(case_study: str, n_sim: int) -> dict:
    encoded_activity = config.OUTCOME_ACTIVITY.get(case_study)

    print(f"  Loading baseline simulations ({n_sim} runs)...")
    baseline_sim = load_baseline_sim(case_study, n_sim, encoded_activity)
    sim_stats = case_level_stats(baseline_sim)

    print(f"  Loading entire real log dataset...")
    real_df = load_real_log(case_study, encoded_activity)
    real_stats = case_level_stats(real_df)
    test_case_ids = load_test_case_ids(case_study)
    real_test_stats = real_stats[real_stats.index.isin(test_case_ids)]

    result = {"case_study": case_study}
    result.update(summarize_stats(real_stats, "real"))
    result.update(summarize_stats(real_test_stats, "real_test"))
    result.update(summarize_stats(sim_stats, "sim_baseline"))
    result.update(by_case_age(case_study, real_test_stats, sim_stats))
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Validate baseline simulations against the real traces of the same test cases "
                     "(paper Table 2 / Figure 5 style check). No delta_CO/delta_RT here."
    )
    parser.add_argument("--n_sim", type=int, default=10)
    parser.add_argument("--case_study", type=str, default=None,
                         help="Run for a single case study only (default: all).")
    parser.add_argument("--out_csv", type=str, default=str(paths.SIMULATION / "baseline_vs_real_validation.csv"))
    args = parser.parse_args()

    case_studies = [args.case_study] if args.case_study else CASE_STUDIES

    print("\n" + "=" * 70)
    print("SEZIONE 1: SIMULAZIONI DA PREFISSO vs LOG REALE")
    print("=" * 70)

    results = []
    for case_study in case_studies:
        print(f"\n=== {case_study} ===")
        try:
            res = compare_case_study(case_study, args.n_sim)
            results.append(res)
            print(
                f"  Real (whole log):  n={res['real_n_traces']:5d}  "
                f"%positive={res['real_pct_positive']:.1f}%  "
                f"duration(days) mean={res['real_mean_duration_days']:.2f} "
                f"median={res['real_median_duration_days']:.2f} "
                f"std={res['real_std_duration_days']:.2f}"
            )
            print(
                f"  Real (test cases): n={res['real_test_n_traces']:5d}  "
                f"%positive={res['real_test_pct_positive']:.1f}%  "
                f"duration(days) mean={res['real_test_mean_duration_days']:.2f} "
                f"median={res['real_test_median_duration_days']:.2f} "
                f"std={res['real_test_std_duration_days']:.2f}"
            )
            print(
                f"  Baseline:          n={res['sim_baseline_n_traces']:5d}  "
                f"%positive={res['sim_baseline_pct_positive']:.1f}%  "
                f"duration(days) mean={res['sim_baseline_mean_duration_days']:.2f} "
                f"median={res['sim_baseline_median_duration_days']:.2f} "
                f"std={res['sim_baseline_std_duration_days']:.2f}"
            )
            gap_pct = res['sim_baseline_pct_positive'] - res['real_test_pct_positive']
            gap_dur = res['sim_baseline_mean_duration_days'] - res['real_test_mean_duration_days']
            print(f"  --> gap vs real test cases: %positive {gap_pct:+.1f} pt | mean duration {gap_dur:+.2f} days")
        except (FileNotFoundError, ValueError) as e:
            print(f"  [SKIPPED] {e}")

    if not results:
        print("No results computed -- check your paths.")
        return

    df = pd.DataFrame(results)
    paths.ensure_dir(paths.SIMULATION)
    df.to_csv(args.out_csv, index=False)
    print(f"\nSaved comparison table to {args.out_csv}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
