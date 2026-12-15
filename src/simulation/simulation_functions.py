"""Helper of the simulations (step 4): the recommendation written on the last event of each prefix."""
import pandas as pd


def build_recommender_df(prev_log: pd.DataFrame, recommendations: dict) -> pd.DataFrame:

    prev_log = prev_log.copy()
    prev_log["recommendation:act"] = None
    prev_log["recommendation:res"] = None

    for case_id, recs in recommendations.items():
        act = recs.get("act", None)
        res = recs.get("res", None)
        case_rows = prev_log[prev_log["case:concept:name"] == case_id]
        if case_rows.empty:
            continue

        if "time:timestamp" in case_rows.columns:
            # stable: events with the same timestamp keep the log order, so the "last" event is the same row
            # SimulatorEngine.apply reads the recommendation from (it sorts the prefix the same way)
            case_rows = case_rows.sort_values("time:timestamp", kind="stable")

        last_index = case_rows.index[-1]
        prev_log.at[last_index, "recommendation:act"] = act
        prev_log.at[last_index, "recommendation:res"] = res

    return prev_log
