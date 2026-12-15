"""Comparison of simulated logs with the real log, case by case: outcome rate and trace duration.

Used by pipeline/4_simulation/4c_validate_baseline.py (baseline runs vs the real traces of the same test cases) and by
experiments/fully_simulated_bpi12/validate_simulated_log.py (fully simulated training log vs the real log).
"""
import pandas as pd
import pm4py

from common import config, paths
from common.config import activity_column_name, case_id_name, end_date_name, resource_column_name, start_date_name
from evaluation.simulation_results import getting_remaining_time, status_encoding
from preprocessing.pre_processing_functions import convert_dtypes_bpi12, remove_short_cases

TEST_LOG_FILENAME = "test_log.csv"


def load_baseline_sim(case_study: str, n_sim: int, encoded_activity):
    """The n_sim baseline runs of the case study, one frame, case ids "<case>_<run>"."""
    baseline_folder = paths.simulation_runs_dir(case_study)
    dataframes = []
    for i in range(n_sim):
        sim_path = baseline_folder / f"sim_{i + 1}.csv"
        sim = pd.read_csv(sim_path, dtype={case_id_name: str})
        if case_study in config.BPI12_DTYPES_CASE_STUDIES:
            sim = convert_dtypes_bpi12(sim, "simulation")
        sim = sim[[case_id_name, start_date_name, end_date_name,
                    activity_column_name, resource_column_name]]
        sim = getting_remaining_time(sim, case_id_name, end_date_name)  # also parses timestamps
        sim = status_encoding(sim, case_study, encoded_activity)
        sim[case_id_name] = sim[case_id_name].astype(str) + "_" + str(i + 1)
        dataframes.append(sim)
    return pd.concat(dataframes, ignore_index=True).reset_index(drop=True)


def case_level_stats(df: pd.DataFrame, case_id_col: str = case_id_name) -> pd.DataFrame:
    """One row per case: duration_days, status (0/1), end (last completion time)."""
    g = df.groupby(case_id_col)
    duration = (g[end_date_name].max() - g[start_date_name].min()).dt.total_seconds() / 86400.0
    status = g["status"].first()
    return pd.DataFrame({"duration_days": duration, "status": status,
                         "end": pd.to_datetime(g[end_date_name].max(), utc=True)})


def summarize_stats(stats: pd.DataFrame, label: str) -> dict:
    """Number of traces, % positive and duration (mean / median / std, days) of case_level_stats(), keys <label>_*."""
    return {
        f"{label}_n_traces": len(stats),
        f"{label}_pct_positive": 100 * stats["status"].mean(),
        f"{label}_mean_duration_days": stats["duration_days"].mean(),
        f"{label}_median_duration_days": stats["duration_days"].median(),
        f"{label}_std_duration_days": stats["duration_days"].std(),
    }


def load_real_log(case_study: str, encoded_activity):
    """The whole real (final) log of the case study, after preprocessing (without the cases with fewer than
    MIN_CASE_EVENTS events, which the running cases, and so the baseline runs, never include), with the status."""
    log_path = paths.final_log(case_study)
    if not log_path.exists():
        raise FileNotFoundError(f"Real event log not found: {log_path}")

    log = pm4py.read_xes(str(log_path))
    real_df = remove_short_cases(pm4py.convert_to_dataframe(log))

    real_df[case_id_name] = real_df[case_id_name].astype(str)

    if real_df.empty:
        raise ValueError(
            f"The real log {log_path} is empty after loading."
        )

    if start_date_name not in real_df.columns:
        raise ValueError(
            f"'{start_date_name}' column not found in the real log for {case_study}; "
            f"cannot compute per-event duration the same way as the simulated log."
        )

    real_df[start_date_name] = pd.to_datetime(real_df[start_date_name], utc=True, errors="coerce")
    real_df[end_date_name] = pd.to_datetime(real_df[end_date_name], utc=True, errors="coerce")

    real_df = status_encoding(real_df, case_study, encoded_activity)
    return real_df


def load_test_case_ids(case_study: str) -> set:
    """Case ids of the test cases, i.e. the cases whose prefixes the baseline simulation continues."""
    test_log_path = paths.preprocessing_dir(case_study) / TEST_LOG_FILENAME
    if not test_log_path.exists():
        raise FileNotFoundError(f"Test prefixes not found: {test_log_path}")
    return set(pd.read_csv(test_log_path, usecols=[case_id_name], dtype={case_id_name: str})[case_id_name])
