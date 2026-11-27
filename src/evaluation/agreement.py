"""The comparison of the predicted and the simulated effect of every recommended point (step 5): the per-point
changes of the two KPIs against the "no recommendation" baseline, the improvement flags, and the agreement between
the predicted and the simulated flags, per point and per prefix.

Used by pipeline/5_evaluation/5b_agreement.py (the report) and 5c_default_vs_new.py.
"""
import numpy as np
import pandas as pd

from common import config, paths
from common.config import case_id_name


def load_tables(case_study: str, method: str = config.METHOD) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the two evaluation tables of one case study written by 5a_build_evaluation_tables.py.

    Args:
        case_study: case study name, e.g. "BAC".
        method: recommendation method, the prefix of the file names, e.g. "exhaustive".

    Returns:
        points: <method>_all_ranks.csv, one row per recommended point (case, rank): predictions with and
            without the recommendation, simulated means with and without it.
        runs: <method>_runs.csv, one row per single simulation run (rank, case, run, status, remaining_time,
            applied); rank 0 = the baseline runs, without recommendation.

    Raises:
        FileNotFoundError: one of the two files is missing.
    """
    table_dir = paths.evaluation_dir(case_study)
    points_path, runs_path = table_dir / f"{method}_all_ranks.csv", table_dir / f"{method}_runs.csv"
    for path in (points_path, runs_path):
        if not path.exists():
            raise FileNotFoundError(f"{path} not found -- run 5a_build_evaluation_tables.py --case_studies {case_study}")
    # case ids read as text in both tables, so that they match when the runs are looked up by case
    points = pd.read_csv(points_path, dtype={case_id_name: str})
    runs = pd.read_csv(runs_path, dtype={case_id_name: str})
    return points, runs


def relative_change_pct(with_rec: pd.Series, without: pd.Series) -> pd.Series:
    """100 * (with - without) / without; 0 when both are 0, +inf when only the baseline is 0.

    Args:
        with_rec: remaining time with the recommendation, one value per point.
        without: remaining time without it (the baseline), same index.

    Returns:
        The relative change in % of the baseline, same index (negative = shorter with the recommendation).
    """
    with_rec, without = with_rec.astype(float), without.astype(float)
    # a zero baseline becomes NaN in the denominator (no division by zero), then filled in below
    out = 100.0 * (with_rec - without) / without.where(without != 0)
    out[(without == 0) & (with_rec == 0)] = 0.0
    out[(without == 0) & (with_rec > 0)] = np.inf
    return out


def kpi_flags(d_out: pd.Series, d_time: pd.Series, ceiling: pd.Series, x: float, y: float) -> pd.DataFrame:
    """Improvement flags from the changes (outcome in pp, time in %), ceiling = outcome already 1 both ways.

    Args:
        d_out: change of the outcome, in percentage points (with - without recommendation), one value per point.
        d_time: relative change of the remaining time, in % of the baseline (negative = shorter).
        ceiling: True where the outcome is already 1 both with and without the recommendation (counts as
            improved); all False on the predicted side.
        x: minimum improvement of one KPI for a good point (pp for the outcome, % for the time).
        y: maximum worsening of the other KPI for a good point.

    Returns:
        One boolean row per point, columns: outcome (outcome improves), time (time improves),
        both (both improve), any (at least one improves), good (good point).
    """
    # strict improvements: outcome higher, time shorter
    out_improves = (d_out > 0) | ceiling
    time_improves = d_time < 0
    # improvements by at least x
    out_by_x = ((d_out > 0) & (d_out >= x)) | ceiling
    time_by_x = (d_time < 0) & (d_time <= -x)
    # good: outcome up by >= x with the time longer by <= y %, or time shorter by >= x % with the outcome down by <= y pp
    good = (out_by_x & (d_time <= y)) | (time_by_x & (d_out >= -y))
    return pd.DataFrame({"outcome": out_improves, "time": time_improves,
                         "both": out_improves & time_improves, "any": out_improves | time_improves, "good": good})


def per_point_simulation(points: pd.DataFrame, runs: pd.DataFrame) -> pd.DataFrame:
    """Per point: the share of the (run with the recommendation, baseline run) pairs in which the run with
    the recommendation has the shorter remaining time (ties 1/2).

    Args:
        points: one row per recommended point, with the columns rank and case id.
        runs: one row per simulation run (rank 0 = baseline), with applied and remaining_time.

    Returns:
        One column, sim_time_win_share, same index as points; NaN where the runs of the point or of its
        baseline are missing.
    """
    runs = runs[runs["applied"].astype(bool)]  # only the runs in which the action was actually applied
    # (rank, case id) -> the runs of that point; (0, case id) -> the baseline runs of that case
    by_key = {key: g for key, g in runs.groupby(["rank", case_id_name])}
    rows = []
    for rank, cid in zip(points["rank"], points[case_id_name]):
        rec, base = by_key.get((rank, cid)), by_key.get((0, cid))  # runs with the recommendation, baseline runs
        if rec is None or base is None or rec.empty or base.empty:
            rows.append({"sim_time_win_share": np.nan})
            continue
        t_rec, t_base = rec["remaining_time"].to_numpy(float), base["remaining_time"].to_numpy(float)
        diff = t_rec[:, None] - t_base[None, :]  # every (run with recommendation, baseline run) pair
        # win = 1, tie = 1/2, loss = 0, averaged over all the pairs
        win_share = float(np.mean((diff < 0) + 0.5 * (diff == 0)))
        rows.append({"sim_time_win_share": win_share})
    return pd.DataFrame(rows, index=points.index)


def build_points(points: pd.DataFrame, runs: pd.DataFrame, x: float, y: float) -> pd.DataFrame:
    """The per-point changes, flags and simulation statistics.

    Args:
        points: the points table from load_tables, one row per recommended point.
        runs: the runs table from load_tables, one row per simulation run.
        x, y: the thresholds of a good point (see kpi_flags).

    Returns:
        The points with simulated means, plus: the four changes (pred_/sim_d_outcome_pp, pred_/sim_d_time_pct),
        the reductions of the remaining time in seconds (pred_/sim_time_reduction, positive = shorter),
        the flags pred_/sim_improves_{outcome,time,both,any}, pred_good, sim_good, and sim_time_win_share.
    """
    # only the points that were simulated (with and without the recommendation)
    p = points.dropna(subset=["sim_status_method_mean", "sim_remaining_time_method_mean",
                              "sim_status_baseline_mean", "sim_remaining_time_baseline_mean"]).copy()
    # changes against the baseline, each on its own side: predicted with vs without, simulated with vs without
    # compute the difference between predicted/simulated with/without in percentage 
    p["pred_d_outcome_pp"] = 100.0 * (p["pred_status_with_rec"] - p["pred_status_no_rec"])
    p["pred_d_time_pct"] = relative_change_pct(p["pred_remaining_time_with_rec"], p["pred_remaining_time_no_rec"])
    p["sim_d_outcome_pp"] = 100.0 * (p["sim_status_method_mean"] - p["sim_status_baseline_mean"])
    p["sim_d_time_pct"] = relative_change_pct(p["sim_remaining_time_method_mean"], p["sim_remaining_time_baseline_mean"])
    # reduction of the remaining time, in seconds: without - with the recommendation (positive = shorter)
    p["pred_time_reduction"] = p["pred_remaining_time_no_rec"] - p["pred_remaining_time_with_rec"]
    p["sim_time_reduction"] = p["sim_remaining_time_baseline_mean"] - p["sim_remaining_time_method_mean"]

    # the ceiling (all runs positive both ways) exists only in the simulation: a predicted probability is never 1
    no_ceiling = pd.Series(False, index=p.index)
    sim_ceiling = (p["sim_status_method_mean"] == 1) & (p["sim_status_baseline_mean"] == 1)
    # compute the point that are good for one kpi, both and the "good" ones
    pred_flags = kpi_flags(p["pred_d_outcome_pp"], p["pred_d_time_pct"], no_ceiling, x, y).add_prefix("pred_improves_")
    sim_flags = kpi_flags(p["sim_d_outcome_pp"], p["sim_d_time_pct"], sim_ceiling, x, y).add_prefix("sim_improves_")
    p = pd.concat([p, pred_flags, sim_flags, per_point_simulation(p, runs)], axis=1)
    return p.rename(columns={"pred_improves_good": "pred_good", "sim_improves_good": "sim_good"})


def agreement(pred: pd.Series, sim: pd.Series) -> dict:
    """2x2 counts of predicted yes/no x simulated yes/no and the shares built on them.

    Args:
        pred: one boolean per point, the flag on the predicted side (e.g. pred_improves_outcome).
        sim: the same flag on the simulated side, same index.

    Returns:
        A dict: n_points; the four cells of the 2x2 table (pred_yes_sim_yes, ...); pred_yes, pred_no and
        pred_yes_pct; sim_yes_given_pred_yes_pct (confirmed by the simulation), sim_yes_given_pred_no_pct
        (the reference) and their difference yes_minus_no_pp; pred_yes_sim_yes_of_all_pct.
    """
    n = len(pred)
    # first letter = predicted, second = simulated (y = yes, n = no); ~ = not
    yy, yn = int((pred & sim).sum()), int((pred & ~sim).sum())
    ny, nn = int((~pred & sim).sum()), int((~pred & ~sim).sum())
    n_pred, n_pred_no = yy + yn, ny + nn  # points predicted yes, predicted no
    # NaN instead of a division by zero when a row of the table is empty
    yes_pct = 100.0 * yy / n_pred if n_pred else np.nan
    no_pct = 100.0 * ny / n_pred_no if n_pred_no else np.nan
    return {"n_points": n, 
            "pred_yes": n_pred, 
            "pred_yes_pct": 100.0 * n_pred / n if n else np.nan,
            "pred_yes_sim_yes": yy, 
            "pred_yes_sim_no": yn, 
            "pred_no_sim_yes": ny, 
            "pred_no_sim_no": nn,
            "sim_yes_given_pred_yes_pct": yes_pct,
            "pred_yes_sim_yes_of_all_pct": 100.0 * yy / n if n else np.nan,
            "pred_no": n_pred_no, 
            "sim_yes_given_pred_no_pct": no_pct,
            "yes_minus_no_pp": yes_pct - no_pct,
            }


def prefix_agreement(p: pd.DataFrame, pred: pd.Series, sim: pd.Series) -> dict:
    """Section 5: precision and recall on the prefixes instead of the points.

    Args:
        p: the points (one row per (case, rank)), with the case id column.
        pred: one boolean per point, the flag on the predicted side (e.g. pred_improves_outcome), same index as p.
        sim: the same flag on the simulated side, same index.

    Returns:
        A dict: n_prefixes; prefix_pred_yes (prefixes with at least one point predicted yes), prefix_sim_yes (at
        least one point simulated yes), prefix_confirmed (at least one point yes on both sides);
        prefix_precision_pct = confirmed / predicted yes, prefix_recall_pct = confirmed / simulated yes.
    """
    # per prefix: does at least one of its points carry the flag (any over the ranks of the prefix)
    flags = pd.DataFrame({"pred": pred, "sim": sim, "both": pred & sim}).groupby(p[case_id_name]).any()
    n_pred, n_sim, n_conf = int(flags["pred"].sum()), int(flags["sim"].sum()), int(flags["both"].sum())
    # NaN instead of a division by zero when no prefix is predicted / simulated yes
    return {"n_prefixes": len(flags),
            "prefix_pred_yes": n_pred,
            "prefix_sim_yes": n_sim,
            "prefix_confirmed": n_conf,
            "prefix_precision_pct": 100.0 * n_conf / n_pred if n_pred else np.nan,
            "prefix_recall_pct": 100.0 * n_conf / n_sim if n_sim else np.nan,
            }
