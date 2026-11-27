"""Choice of the example cases of the predicted-vs-simulated figures (pipeline/6_figures/6b_plot_case_comparison.py
--list_candidates, and experiments/fully_simulated_bpi12/plot_real_vs_sim_approach.py).

A case is a good example when every rank it was recommended at has a usable simulated point (and the baseline too:
a rank's simulated point is missing whenever every one of its n_sim runs reported the recommendation unreachable
from the replayed prefix marking, sim_rec_applied_fraction == 0), and when its points are visually separated in
the (outcome, remaining time) plane: a case where every point coincides makes for an uninformative plot.
"""
import numpy as np
import pandas as pd

from common import config, paths
from common.config import case_id_name
from predictive_models.predictive_models_functions import SECONDS_PER_DAY
from preprocessing.get_features import load_case_study


def spread_score(sim_x, sim_y, base_x: float, base_y: float) -> tuple[float, float]:
    """(range of the points' positions, their mean distance from the baseline point); their sum is the spread
    score (higher = more visually separated points)."""
    sim_x, sim_y = np.asarray(sim_x, dtype=float), np.asarray(sim_y, dtype=float)
    rank_spread = float(np.hypot(sim_x.max() - sim_x.min(), sim_y.max() - sim_y.min()))
    mean_dist_from_baseline = float(np.mean(np.hypot(sim_x - base_x, sim_y - base_y)))
    return rank_spread, mean_dist_from_baseline


def get_prefix_lengths(test_log: pd.DataFrame) -> pd.Series:
    """str(case_id) -> number of historical events in test_log.csv (the prefix length at the
    recommendation point). Same definition as 6b_plot_case_comparison.py's get_prefix_length,
    vectorised over every case at once."""
    counts = test_log.groupby(case_id_name).size()
    counts.index = counts.index.astype(str)
    return counts


def find_complete_cases(eval_table: pd.DataFrame, min_ranks: int = 2) -> pd.DataFrame:
    """One row per case_id that has a finite sim_status_method_mean AND
    sim_remaining_time_method_mean for EVERY rank it was recommended at, plus a finite
    baseline (sim_status_baseline_mean / sim_remaining_time_baseline_mean).

    The table only has a row for the ranks the case actually got a recommendation at: with the
    confidence filter a case often has fewer than k (the Pareto front of the surviving candidates
    is small), so requiring all k ranks would leave almost no case. A case qualifies with at least
    min_ranks recommended ranks, all of them simulated.

    Returns a DataFrame with case_id, k_total, n_ranks and a 'spread_score' column (higher = more
    visually separated rank/baseline points in the (outcome, remaining time) plane -- range of
    the ranks' positions plus their mean distance from the baseline). The remaining time (days) is
    divided by the 95th percentile of the simulated baseline remaining time of the table, so that it
    weighs about as much as the outcome (in [0, 1]) in the distances.
    """
    baseline_days = eval_table["sim_remaining_time_baseline_mean"].to_numpy(dtype=float) / SECONDS_PER_DAY
    time_scale = float(np.nanpercentile(baseline_days, 95)) if np.isfinite(baseline_days).any() else 1.0
    time_scale = time_scale if time_scale > 0 else 1.0
    rows = []
    for cid, g in eval_table.groupby(case_id_name):
        g = g.sort_values("rank")
        k_total = int(g["k_total"].iloc[0])
        if len(g) < min_ranks:
            continue  # too few recommended ranks to compare

        sim_x = g["sim_status_method_mean"].to_numpy(dtype=float)
        sim_y = g["sim_remaining_time_method_mean"].to_numpy(dtype=float) / SECONDS_PER_DAY / time_scale
        if not np.all(np.isfinite(sim_x)) or not np.all(np.isfinite(sim_y)):
            continue  # at least one rank has no usable simulation run

        base_x = float(g["sim_status_baseline_mean"].iloc[0])
        base_y = float(g["sim_remaining_time_baseline_mean"].iloc[0]) / SECONDS_PER_DAY / time_scale
        if not (np.isfinite(base_x) and np.isfinite(base_y)):
            continue  # baseline itself missing

        rank_spread, mean_dist_from_baseline = spread_score(sim_x, sim_y, base_x, base_y)

        rows.append({
            case_id_name: str(cid),
            "k_total": k_total,
            "n_ranks": len(g),
            "rank_spread": rank_spread,
            "mean_dist_from_baseline": mean_dist_from_baseline,
            "spread_score": rank_spread + mean_dist_from_baseline,
        })

    return pd.DataFrame(rows)


def list_candidates(case_study: str, top_n: int = 5, min_ranks: int = 2) -> list[str]:
    """Print the case_ids with every recommended rank (at least min_ranks) + the baseline simulated, ranked by
    spread score within short/medium/long prefix-length bands (tertiles among the qualifying cases, so one
    interesting example per band can be picked); returns the best case_id of each band."""
    table_path = paths.evaluation_dir(case_study) / f"{config.METHOD}_all_ranks.csv"
    if not table_path.exists():
        raise SystemExit(f"No evaluation table at {table_path} -- run 5a_build_evaluation_tables.py first.")

    eval_table = pd.read_csv(table_path, dtype={case_id_name: str})
    complete = find_complete_cases(eval_table, min_ranks)
    if complete.empty:
        raise SystemExit(
            f"No case_id in {table_path} has at least {min_ranks} recommended ranks, all simulated, plus the baseline."
        )

    _, _, test_log = load_case_study(case_study)
    prefix_lengths = get_prefix_lengths(test_log)
    complete["prefix_length"] = complete[case_id_name].map(prefix_lengths)
    complete = complete.dropna(subset=["prefix_length"]).copy()
    complete["prefix_length"] = complete["prefix_length"].astype(int)

    print(f"{len(complete)} / {eval_table[case_id_name].nunique()} case_ids in {table_path.name} "
          f"have every recommended rank (at least {min_ranks}) + the baseline simulated.\n")

    # Tertile bands over prefix length (short / medium / long prefixes)
    q1, q2 = complete["prefix_length"].quantile([1 / 3, 2 / 3])
    bands = [
        ("short", complete["prefix_length"] <= q1),
        ("medium", (complete["prefix_length"] > q1) & (complete["prefix_length"] <= q2)),
        ("long", complete["prefix_length"] > q2),
    ]

    best_per_band = []
    for band_name, mask in bands:
        band_df = complete.loc[mask].sort_values("spread_score", ascending=False).head(top_n)
        if not band_df.empty:
            best_per_band.append(band_df[case_id_name].iloc[0])
        print(f"--- {band_name} prefix (<= {q1:.0f} / <= {q2:.0f} / > {q2:.0f} events) "
              f"-- top {len(band_df)} by spread ---")
        if band_df.empty:
            print("  (none)")
        else:
            print(band_df[[case_id_name, "prefix_length", "n_ranks", "rank_spread",
                           "mean_dist_from_baseline", "spread_score"]]
                  .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        print()

    # the best case of each prefix band, in one command (each run of 6b replaces the previous figures)
    ids = ",".join(best_per_band)
    print("Plot the best case of each band with:")
    print(f"  python pipeline/6_figures/6b_plot_case_comparison.py --case_study {case_study} --case_ids {ids}")
    return best_per_band
