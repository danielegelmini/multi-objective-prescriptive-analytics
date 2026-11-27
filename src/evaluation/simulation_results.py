"""Reading the simulated logs for the evaluation (steps 4c and 5): remaining time and outcome (status) of every
simulated case, and their averages over the n_sim runs of each test case."""
import numpy as np
import pandas as pd

from common.config import BPI12_DTYPES_CASE_STUDIES, case_id_name
from preprocessing.pre_processing_functions import convert_dtypes_bpi12


def _parse_timestamp_column(series):
    """Truncate at the first '+' (timezone offset) and first '.' (fractional seconds) -- the
    same truncation the old per-row datetime.strptime(..., '%Y-%m-%d %H:%M:%S') helper did --
    then parse the whole column in one C-level pass instead of one Python call per row."""
    truncated = series.astype(str).str.split('+').str[0].str.split('.').str[0]
    return pd.to_datetime(truncated, format='%Y-%m-%d %H:%M:%S')

def getting_remaining_time(dataframe, case_id_name, end_date_name):
    dataframe['time:timestamp'] = _parse_timestamp_column(dataframe['time:timestamp'])
    dataframe['start:timestamp'] = _parse_timestamp_column(dataframe['start:timestamp'])

    # remaining_time for a row is (last event's end time in its trace) - (this row's end time).
    # The original computed this with a per-trace filter + per-row .loc assignment (O(n_traces * n));
    # groupby-transform('max') gets the same per-trace last-end-time in one vectorized pass.
    last_end = dataframe.groupby(case_id_name)[end_date_name].transform('max')
    dataframe['remaining_time'] = (last_end - dataframe[end_date_name]).dt.total_seconds()

    return dataframe.sort_values(by=[case_id_name, end_date_name]).reset_index(drop=True)

def status_encoding(df: pd.DataFrame, case_study: str, encoded_activity: str | None = None) -> pd.DataFrame:

    if case_study == "BAC":
        # Status=0 if any forbidden activity appears in the case, else 1
        forbidden = {"Back-Office Adjustment Requested", "Network Adjustment Requested"}
        has_forbidden = df["concept:name"].isin(forbidden).groupby(df["case:concept:name"]).transform("any")
        status_per_row = (~has_forbidden).astype(int)
    else:
        if not encoded_activity:
            raise ValueError("encoded_activity must be provided for non-BAC case studies")
        has_activity = (df["concept:name"] == encoded_activity).groupby(df["case:concept:name"]).transform("any")
        status_per_row = has_activity.astype(int)

    # transform('any') is a Cython-optimized groupby reduction, unlike the original's
    # per-group Python lambda via groupby().apply() -- both give one status per case,
    # broadcast back to every row of that case.
    df["status"] = status_per_row

    return df.sort_values(by=["case:concept:name", "time:timestamp"]).reset_index(drop=True)

def compute_res_and_status(case_study, rec_df, test_simu, n_sim, excluded_by_run=None, runs_out=None):
    """
    Per trace_id, aggregate remaining_time and status over the n_sim simulation runs.

    Reference point -- remaining_time is read at the LAST event of the replayed
    historical prefix, positional index ``repl_id`` (NOT ``repl_id + 1``). That is
    the remaining time measured from the decision point, ``case_end - end(last
    prefix event)`` -- exactly the reference the offline predictive time-model
    target uses. Reading one event later would silently drop the sojourn time of
    the first post-prefix event (which in BAC can be months) and break the
    comparison with the model prediction.

    Returns three dicts keyed by trace_id (the sigmoid_mm average was removed on
    2026-10-12 with the sigmoid_mm target: the time model predicts days):
      - res_seconds : mean remaining_time in seconds (np.nan if no usable run).
      - res_status  : mean status (np.nan if no usable run).
      - res_applied_fraction : fraction of the runs that had data for the case in
                      which the recommendation was actually applied (1.0 for the
                      baseline / when excluded_by_run is None). Runs listed in
                      excluded_by_run are dropped from every average above.

    excluded_by_run : optional {run_index (1-based): set(str(trace_id))} listing
      (case, run) pairs where the recommendation was reported unreachable and the
      run therefore continued as a free simulation -- see
      sim_<i>_unreachable_recommendations.csv. Those runs do not measure "the
      recommendation applied" and are excluded.

    runs_out : optional list; when given, one dict per (trace_id, run) with data is appended
      to it -- {case id, "run", "status", "remaining_time", "applied"} (applied False for the
      runs excluded above) -- i.e. the single runs the averages are made of.
    """
    if case_study in BPI12_DTYPES_CASE_STUDIES:
        test_simu = convert_dtypes_bpi12(test_simu, 'simulation')
        rec_df = convert_dtypes_bpi12(rec_df, 'simulation_')

    excluded_by_run = excluded_by_run or {}

    res_seconds = {}
    res_status = {}
    res_applied_fraction = {}
    trace_ids = rec_df[case_id_name].unique()

    # repl_id per trace_id, first occurrence -- matches the original
    # rec_df[rec_df[case_id_name] == trace_id]['repl_id'].values[0] lookup.
    repl_id_by_trace = rec_df.groupby(case_id_name)['repl_id'].first()

    # Split test_simu into one frame per "<trace_id>_<sim run>" group once, up front, instead of
    # re-scanning the whole (potentially huge) concatenated-across-n_sim frame with a boolean mask
    # on every (trace_id, sim run) pair -- that repeated full-frame filter was the bottleneck.
    # Each such group's rows are already contiguous and chronologically ordered (getting_remaining_time
    # / status_encoding sort by [case_id_name, time:timestamp] before the sim suffix is appended and
    # the runs are concatenated), so .iloc[rec_index] on the group is exactly what the original's
    # trace_df.loc[start_index + rec_index] positional lookup computed.
    sim_groups = {key: group for key, group in test_simu.groupby(case_id_name)}

    for trace_id in trace_ids:
        rec_index = int(repl_id_by_trace.loc[trace_id])
        remaining_times = []
        statuses = []
        n_runs_with_data = 0
        n_runs_applied = 0
        for i in range(n_sim):
            run_index = i + 1
            idx_sim = str(trace_id) + "_" + str(run_index)
            trace_df = sim_groups.get(idx_sim)
            if trace_df is None or trace_df.empty:
                continue
            n_runs_with_data += 1
            if rec_index >= len(trace_df):
                remaining_time = 0.0  # replayed prefix already at case end
            else:
                remaining_time = float(trace_df['remaining_time'].iloc[rec_index])
            applied = str(trace_id) not in excluded_by_run.get(run_index, ())
            if runs_out is not None:
                runs_out.append({case_id_name: trace_id, "run": run_index, "status": int(trace_df['status'].iloc[0]),
                                 "remaining_time": remaining_time, "applied": applied})
            if not applied:
                continue  # recommendation not applied this run -> not a "rec applied" measurement
            n_runs_applied += 1
            if remaining_time < 0:
                print(idx_sim)
            remaining_times.append(remaining_time)
            statuses.append(trace_df['status'].iloc[0])

        if remaining_times:
            res_seconds[trace_id] = float(np.mean(remaining_times))
            res_status[trace_id] = float(np.mean(statuses))
        else:
            res_seconds[trace_id] = np.nan
            res_status[trace_id] = np.nan

        res_applied_fraction[trace_id] = (
            n_runs_applied / n_runs_with_data if n_runs_with_data else np.nan
        )

    return res_seconds, res_status, res_applied_fraction
