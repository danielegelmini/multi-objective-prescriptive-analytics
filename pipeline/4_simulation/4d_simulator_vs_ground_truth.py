#!/usr/bin/env python3
"""
Step 4d: the simulator (ProSiT) against the ground truth, for the baseline (no recommendation) and the method
(rank-1 recommendation) -- until 2026-11-27 section 3 of the notebook 2_MAE_residual_visualisation.ipynb.

For every test case with a rank-1 recommendation:
  - ground truth = remaining_time at the decision point (test_log_with_last_act.csv, one row per case): end of the
    real case minus end of the last event of the prefix;
  - baseline / method = the mean simulated remaining time over the n_sim ProSiT runs
    (sim_remaining_time_baseline_mean / sim_remaining_time_method_mean of outputs/5_evaluation/<cs>/
    exhaustive_all_ranks.csv, so it needs step 5a), measured from the same point.
The method only counts the cases whose recommendation could be applied in the simulation (n_method_usable); with the
fitness-1 nets (since 2026-10-09) every recommendation is applicable. Everything is in days.

  3a - residuals: ground truth - simulated (positive => the simulation ends earlier than reality; 0 = perfect).
       The baseline's offset from 0 is simulator bias; the shift baseline -> method is the recommendation's effect
       (the real case did not follow the recommendation, so the method is not expected to match reality).
  3b - case durations, whole log vs baseline: the duration of the cases (first start -> last end, days) of the
       whole real log against the simulated cases of the baseline runs (real prefix + one baseline continuation,
       one value per run, not the per-case mean). Same comparison as Table tab:ev:simcheck and Figure
       fig:ev:simdur of the thesis. The remaining time alone cannot be compared with the whole log, since it
       depends on where the prefix is cut.

Writes, in outputs/4_simulation/simulator_vs_ground_truth/: simulator_vs_ground_truth.txt, one .csv per table, and
the figures simulation_residuals.pdf and duration_log_vs_sim.pdf.

Usage (from the repository root):
    python pipeline/4_simulation/4d_simulator_vs_ground_truth.py
"""
import argparse
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from common import config, paths
from common.config import end_date_name as END_DATE_NAME, start_date_name as START_DATE_NAME
from predictive_models.model_evaluation import DATASETS, case_study_of, save_tables
from predictive_models.predictive_models_functions import SECONDS_PER_DAY
from simulation.validation import case_level_stats, load_real_log

warnings.filterwarnings("ignore")

OUT_DIR = paths.SIMULATION / "simulator_vs_ground_truth"


def load_simulation_residuals_days(dataset_key, method=config.METHOD, rank=1):
    """Per-case remaining time in DAYS -- ground truth plus the baseline and the
    method's rank-``rank`` simulation -- and the residuals ``ground truth -
    simulated`` (same sign convention as make_result: positive => simulated is
    shorter than reality).

    Ground truth = ``remaining_time`` at the decision point (one row per case in
    ``test_log_with_last_act.csv``). Simulated = mean over the n_sim ProSiT runs
    (``sim_remaining_time_*_mean``), from ``outputs/5_evaluation/<cs>/<method>_all_ranks.csv``.
    Baseline and method share the same per-case prefix offset, so each residual
    also equals the residual on the full trace duration.
    """
    case_study = case_study_of(dataset_key)
    ev = pd.read_csv(
        paths.evaluation_dir(case_study) / f"{method}_all_ranks.csv",
        dtype={"case:concept:name": str},
    )
    ev = ev[ev["rank"] == rank].drop_duplicates("case:concept:name")
    gt = pd.read_csv(
        paths.preprocessing_dir(case_study) / "test_log_with_last_act.csv",
        dtype={"case:concept:name": str},
        usecols=["case:concept:name", "remaining_time"],
    ).drop_duplicates("case:concept:name")
    m = ev.merge(gt, on="case:concept:name", how="inner")
    day = 86400.0
    true_d = (m["remaining_time"] / day).to_numpy(dtype=float)
    base_d = (m["sim_remaining_time_baseline_mean"] / day).to_numpy(dtype=float)
    meth_d = (m["sim_remaining_time_method_mean"] / day).to_numpy(dtype=float)
    return {
        "true_days": true_d,
        "baseline_days": base_d,
        "method_days": meth_d,
        "baseline": true_d - base_d,     # residual: ground truth - simulated
        "method": true_d - meth_d,
        "rank": rank,
        "n_cases": int(len(m)),
    }


def simulation_residuals_table(sim_resid):
    """Median / mean of the ``ground truth - simulated`` residual (days) per
    dataset, baseline vs method. Positive => simulation ends earlier than reality.
    """
    rows = []
    for name, r in sim_resid.items():
        b = r["baseline"][np.isfinite(r["baseline"])]
        me = r["method"][np.isfinite(r["method"])]
        rows.append({
            "dataset": name,
            "n_cases": r["n_cases"],
            "n_method_usable": int(len(me)),
            "true_RT_median_d": round(float(np.nanmedian(r["true_days"])), 2),
            "baseline_resid_median_d": round(float(np.median(b)), 2),
            "baseline_resid_mean_d": round(float(np.mean(b)), 2),
            "method_resid_median_d": round(float(np.median(me)), 2),
            "method_resid_mean_d": round(float(np.mean(me)), 2),
        })
    return pd.DataFrame(rows).set_index("dataset")


def _clip_range(arrays, clip_quantile, floor=None):
    pooled = np.concatenate([a[np.isfinite(a)] for a in arrays])
    lo, hi = np.quantile(pooled, [clip_quantile, 1.0 - clip_quantile])
    if floor is not None:
        lo = max(lo, floor)
    return float(min(lo, 0.0) if floor is None else lo), float(max(hi, 0.0) if floor is None else hi)


def _shared_bottom_legend(fig, ax):
    h, lbl = ax.get_legend_handles_labels()
    seen = {}
    for hi_, li_ in zip(h, lbl):
        seen.setdefault(li_, hi_)
    fig.legend(seen.values(), seen.keys(), loc="lower center", ncol=len(seen),
               bbox_to_anchor=(0.5, -0.02), fontsize=9)


def plot_simulation_residuals_days(sim_resid, out_path, *, clip_quantile=0.02,
                                   suptitle="Residual: ground truth - simulated remaining time (days)"):
    """1x4 grid, one column per dataset: overlaid residual distributions
    (histogram + KDE) of the baseline and the method. Residual = ground truth -
    simulated remaining time, in real days; 0 = simulation matches reality,
    positive = simulation ends earlier than reality. x-axis clipped to the
    central 1 - 2*clip_quantile of the pooled residuals.
    """
    names = list(sim_resid)
    fig, axes = plt.subplots(1, len(names), figsize=(4.7 * len(names), 4.6), squeeze=False)
    for ax, name in zip(axes[0, :], names):
        r = sim_resid[name]
        b = r["baseline"][np.isfinite(r["baseline"])]
        me = r["method"][np.isfinite(r["method"])]
        lo, hi = _clip_range([b, me], clip_quantile)
        is_first = ax is axes[0, 0]
        for data, color, lab in ((b, "gray", "baseline (no rec.)"),
                                 (me, "steelblue", f"method (rank {r['rank']})")):
            inside = data[(data >= lo) & (data <= hi)]
            sns.histplot(inside, kde=True, ax=ax, color=color, stat="density",
                         alpha=0.4, bins=40, label=lab if is_first else None)
        ax.axvline(0.0, color="black", lw=1.2, ls="--",
                   label="simulated = ground truth" if is_first else None)
        ax.set_title(f"{name}\nn = {len(me)}   true med RT {np.nanmedian(r['true_days']):.1f} d\n"
                     f"resid med:  base {np.median(b):+.1f}  /  method {np.median(me):+.1f} d",
                     fontsize=9.5, fontweight="bold")
        ax.set_xlabel("ground truth - simulated  (days)", fontsize=9)
        ax.set_ylabel("density" if is_first else "", fontsize=9)
        ax.set_xlim(lo, hi)
        ax.grid(True, linestyle=":", alpha=0.5)
    _shared_bottom_legend(fig, axes[0, 0])
    fig.suptitle(suptitle, fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def load_case_durations_log_vs_baseline(dataset_key):
    """Case durations in DAYS (first start -> last end) of the whole real log and of the simulated cases of
    the baseline runs: the comparison of Table tab:ev:simcheck / Figure fig:ev:simdur of the thesis.

    Whole log: the final log of the case study, read as 4c_validate_baseline.py does. Simulated case =
    real prefix of a running case + one baseline continuation (one value per RUN), so its duration is
    (end of the last prefix event - first start of the prefix, from ``test_log.csv``) + the remaining time of
    the run (rank 0 of ``outputs/5_evaluation/<cs>/exhaustive_runs.csv``). The remaining time alone cannot be
    compared with the whole log, since it depends on where the prefix is cut.
    """
    case_study = case_study_of(dataset_key)
    real = case_level_stats(load_real_log(case_study, config.OUTCOME_ACTIVITY.get(case_study)))
    case_col = "case:concept:name"
    prefix = pd.read_csv(paths.preprocessing_dir(case_study) / "test_log.csv",
                         usecols=[case_col, START_DATE_NAME, END_DATE_NAME], dtype={case_col: str})
    for col in (START_DATE_NAME, END_DATE_NAME):
        prefix[col] = pd.to_datetime(prefix[col], format="mixed", utc=True)
    g = prefix.groupby(case_col)
    prefix_days = (g[END_DATE_NAME].max() - g[START_DATE_NAME].min()).dt.total_seconds() / SECONDS_PER_DAY
    runs = pd.read_csv(paths.evaluation_dir(case_study) / f"{config.METHOD}_runs.csv", dtype={case_col: str})
    base = runs[runs["rank"] == 0]
    return {
        "real_days": real["duration_days"].to_numpy(dtype=float),
        "baseline_days": (base[case_col].map(prefix_days) + base["remaining_time"] / SECONDS_PER_DAY)
                         .to_numpy(dtype=float),
    }


def case_durations_table(durations):
    """Number of cases, mean / median / std of the case duration (days): whole log vs baseline runs."""
    rows = []
    for name, d in durations.items():
        for label, key in (("whole real log", "real_days"), ("baseline runs", "baseline_days")):
            x = d[key]
            rows.append({"dataset": name, "sample": label, "cases": len(x), "mean (d)": round(float(np.mean(x)), 1),
                         "median (d)": round(float(np.median(x)), 1), "std (d)": round(float(np.std(x, ddof=1)), 1)})
    return pd.DataFrame(rows).set_index(["dataset", "sample"])


def plot_case_durations_log_vs_baseline(durations, out_path, *, quantile=0.98,
                                        suptitle="Case duration (days): whole real log vs baseline runs"):
    """1x4 grid, one column per dataset: overlaid distributions (histogram + KDE, density) of the case
    duration of the whole real log and of the baseline runs. x-axis up to the ``quantile`` of the two
    samples pooled. Same figure as fig:ev:simdur of the thesis, which has no suptitle.
    """
    names = list(durations)
    fig, axes = plt.subplots(1, len(names), figsize=(13, 3.4), squeeze=False)
    for ax, name in zip(axes[0, :], names):
        d = durations[name]
        series = ((d["real_days"], "#2ca02c", "Whole real log"), (d["baseline_days"], "steelblue", "Baseline runs"))
        hi = float(np.quantile(np.concatenate([s for s, _, _ in series]), quantile))
        is_first = ax is axes[0, 0]
        for data, color, label in series:
            sns.histplot(data[data <= hi], kde=True, ax=ax, color=color, stat="density", alpha=0.3,
                         binrange=(0.0, hi), bins=40, label=label if is_first else None)
        ax.set_xlim(0.0, hi)
        ax.set_title(name, fontsize=13, fontweight="bold")
        ax.set_xlabel("Case duration (days)", fontsize=11)
        ax.set_ylabel("Density" if is_first else "", fontsize=11)
        ax.tick_params(labelsize=9.5)
        ax.grid(True, linestyle=":", alpha=0.6)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), bbox_to_anchor=(0.5, -0.04), fontsize=10)
    fig.suptitle(suptitle, fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Simulator vs ground truth (step 4d).")
    parser.add_argument("--no_figures", action="store_true", help="Only the tables, no figures.")
    args = parser.parse_args()
    paths.ensure_dir(OUT_DIR)

    sim_resid = {name: load_simulation_residuals_days(name, method=config.METHOD, rank=1) for name in DATASETS}
    case_durations = {name: load_case_durations_log_vs_baseline(name) for name in DATASETS}
    save_tables({
        "simulation_residuals": simulation_residuals_table(sim_resid),
        "case_durations": case_durations_table(case_durations),
    }, OUT_DIR, "simulator_vs_ground_truth", "SIMULATOR VS GROUND TRUTH (step 4d)")

    if args.no_figures:
        return
    plot_simulation_residuals_days(sim_resid, OUT_DIR / "simulation_residuals.pdf")
    plot_case_durations_log_vs_baseline(case_durations, OUT_DIR / "duration_log_vs_sim.pdf")


if __name__ == "__main__":
    main()
