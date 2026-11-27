#!/usr/bin/env python3
"""
Step 4b: given a case study, this script:
  1. Loads the simulator: the Petri net and its simulation parameters, cached by 4a_discover_simulator.py under
     outputs/4_simulation/<case_study>/simulator/ (run 4a first: this script never discovers them).
  2. Loads the test log (the prefixes of the cases running at t_split).
  3. Simulates the baseline scenario (no recommendation) -> outputs/4_simulation/<case_study>/baseline/.
  4. Simulates the recommendations, k ranks (k=1 by default -- one recommendation per case). Each
     rank reads its own recommendations_{case_study}_exhaustive_top{rank}of{k}.csv (3a_recommend.py) and saves
     the simulated logs sim_<i>.csv under outputs/4_simulation/<case_study>/exhaustive/<rank>/.
  5. Writes outputs/4_simulation/<case_study>/simulation_summary.txt.

Usage (from the repository root):
    python pipeline/4_simulation/4b_simulate.py --case_study bpi17_before --n_sim 10 --k 5
    python pipeline/4_simulation/4b_simulate.py --case_study BAC --k 5 --summary_only
"""
import argparse
import sys
import uuid
import warnings
from pathlib import Path
from datetime import datetime
from typing import List, Optional

import numpy as np
import pandas as pd
import pm4py

from common import config, paths
from simulation.simulation_functions import build_recommender_df
from simulation.simulator_discovery import PETRI_NETS, load_cached_parameters, petri_net_path
from preprocessing.train_test_split import load_split_time
from preprocessing.pre_processing_functions import convert_dtypes_bpi12
from preprocessing.get_features import get_features

from prosit.simulator import SimulatorEngine

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Event log column names (constants)
# ---------------------------------------------------------------------------
CASE_ID_NAME = config.case_id_name
START_DATE_NAME = config.start_date_name
END_DATE_NAME = config.end_date_name
ACTIVITY_COLUMN_NAME = config.activity_column_name
RESOURCE_COLUMN_NAME = config.resource_column_name
METHOD = config.METHOD


def parse_args():
    parser = argparse.ArgumentParser(
        description="Simulate the baseline and the recommendations of a case study (step 4b)."
    )
    parser.add_argument(
        "--case_study", type=str, default="BAC",
        help="Case study (default: BAC)",
    )
    parser.add_argument(
        "--n_sim", type=int, default=10,
        help="Number of simulation runs to perform per method/rank (default: 10)",
    )
    parser.add_argument(
        "--k", type=int, default=5,
        help="Number of diverse recommendation ranks to simulate (default: 5). "
             "Expects recommendations_{case_study}_exhaustive_top{rank}of{k}.csv files "
             "(rank 1..k) and saves results under outputs/4_simulation/<case_study>/exhaustive/<rank>/.",
    )
    parser.add_argument(
        "--case_ids", type=str, default=None,
        help="Optional path to a text file with one case id per line to filter log_rec on. "
             "If omitted, all cases in the test log are simulated.",
    )
    parser.add_argument(
        "--petri_net", choices=PETRI_NETS, default="fitness1",
        help="Petri net simulated: 'fitness1' (default; petri_net_fitness1_<case_study>.pnml, replays the whole log "
             "so every recommendation can be applied) or 'bestfscore' (petri_net_bestfscore_<case_study>.pnml, the "
             "Split Miner net with the best F-score used before 2026-10-09). Each net has its own parameters cache "
             "(4a_discover_simulator.py --petri_net).",
    )
    parser.add_argument(
        "--legacy_routing", action="store_true",
        help="Simulate with the previous routing (one weight model per transition, waiting time "
             "per resource) instead of 'time first, then route', and ignore the activities in "
             "progress at the split.",
    )
    parser.add_argument(
        "--recommendation_wait", choices=("transition", "place", "resource"), default="transition",
        help="With 'time first, then route', when the recommended activity starts: 'transition' (default) draws "
             "the wait of the place knowing the recommended transition (the waits observed in the place weighted "
             "by how likely that transition is after each of them); 'place' draws it as for any other step, "
             "whatever comes next (the behaviour before 2026-10-20); 'resource' takes the waiting time of the "
             "recommended resource, as in Vinci's prosit.",
    )
    parser.add_argument(
        "--decision_at_split", action="store_true",
        help="Treat t_split as the decision instant: nothing is simulated before it for a case idle at the split (its "
             "first event waits at least the idle time), while a case busy at the split (an activity in progress, "
             "which one is not used) starts its next event before the split and ends it after. Off by default: the "
             "decision is taken right after the last activity completed before the split, the same information the "
             "recommender has, and the continuation is simulated from there with no constraint (t_split only selects "
             "the test prefixes).",
    )
    parser.add_argument(
        "--complete_running_activities", action="store_true",
        help="Behaviour before 2026-10-07 (implies --decision_at_split): complete the activities in progress at the "
             "split first, with their real activity, start and resource, before simulating anything else.",
    )
    parser.add_argument(
        "--summary_only", action="store_true",
        help="Do not simulate: only rebuild outputs/4_simulation/<case_study>/simulation_summary.txt from the "
             "results on disk.",
    )
    return parser.parse_args()


def setup_simulator(case_study: str, legacy_routing: bool = False, petri_net: str = "fitness1") -> SimulatorEngine:
    """Build the SimulatorEngine of this case study from its Petri net and the simulation parameters cached by
    4a_discover_simulator.py (outputs/4_simulation/<case_study>/simulator/).

    Args:
        case_study: name of the case study (e.g. "BPI12", "BAC").
        legacy_routing: if True, simulate with the previous routing (per-transition weights and
            per-resource waiting times) instead of "time first, then route"; a cache without the
            time-first models is accepted only then.
        petri_net: which net to simulate, "fitness1" (default) or "bestfscore" (see PETRI_NETS). The
            parameters cache is named after the net, so the two never mix.

    Returns:
        A ready-to-use SimulatorEngine.

    Raises:
        FileNotFoundError: if there is no usable cache (run 4a_discover_simulator.py first).
    """
    pnml_path = petri_net_path(case_study, petri_net)
    params_cache_path = paths.simulator_params(case_study, pnml_path)
    params = load_cached_parameters(pnml_path, params_cache_path, require_time_first=not legacy_routing)
    if params is None:
        raise FileNotFoundError(
            f"No usable simulation parameters at {params_cache_path}: run first\n"
            f"    python pipeline/4_simulation/4a_discover_simulator.py --case_study {case_study} --petri_net {petri_net}"
        )

    engine = SimulatorEngine(params)
    engine.use_time_first = not legacy_routing
    print(f"Routing: {'previous (per-transition weights)' if legacy_routing else 'time first, then route'}\n")
    return engine


def load_inputs(case_study: str, case_ids_path: Optional[str]) -> tuple[pd.DataFrame, Optional[List[str]]]:
    """Load the test log, reduced to the columns needed for simulation, and the optional case-id filter.

    The test log is restricted to the base event-log columns plus whatever case-specific (continuous/categorical) feature columns get_features() declares for this case study -- everything else is dropped.

    Args:
        case_study: name of the case study, used to look up its feature list.
        case_ids_path: optional path to a text file with one case id per line.

    Returns:
        (clean_prev_log, case_ids): the reduced test log, and the case-id
        filter list (None if case_ids_path was not provided).
    """
    test_log_path = paths.preprocessing_dir(case_study) / "test_log.csv"
    print(f"Loading test log (running traces): {test_log_path}")
    # case ids and resources as text for every scenario: the simulator's resources come from the .xes log
    # (strings), and BPI12's numeric resource ids read as integers matched none of them in the baseline,
    # which (unlike the recommendation runs) does not go through convert_dtypes_bpi12 -- so there the
    # prefix events did not occupy the resources
    prev_log = pd.read_csv(test_log_path, parse_dates=[END_DATE_NAME, START_DATE_NAME],
                           dtype={CASE_ID_NAME: str, RESOURCE_COLUMN_NAME: str})

    base_columns = [
        CASE_ID_NAME, ACTIVITY_COLUMN_NAME, RESOURCE_COLUMN_NAME,
        START_DATE_NAME, END_DATE_NAME, "NEXT_ACTIVITY", "NEXT_RESOURCE",
    ]
    _, _, _, continuous_features, categorical_features, _ = get_features(case_study)
    engineered_continuous_exact = {
        "time_from_start", "time_from_previous_event(start)", "event_duration",
    }
    engineered_continuous_prefix = "# ACTIVITY="
    base_categorical_already_included = {
        ACTIVITY_COLUMN_NAME, RESOURCE_COLUMN_NAME,
        "NEXT_ACTIVITY", "NEXT_RESOURCE", "weekday",
    }
    raw_continuous = [
        c for c in continuous_features
        if c not in engineered_continuous_exact
        and not c.startswith(engineered_continuous_prefix)
    ]
    raw_categorical = [
        c for c in categorical_features
        if c not in base_categorical_already_included
    ]
    case_specific_columns = [c for c in (raw_continuous + raw_categorical) if c in prev_log.columns]
    missing = [c for c in (raw_continuous + raw_categorical) if c not in prev_log.columns]
    if missing:
        print(
            f"The following case-specific columns from get_features('{case_study}') "
            f"were NOT found in test_log.csv: {missing}"
        )
    selected_columns = base_columns + [c for c in case_specific_columns if c not in base_columns]
    clean_prev_log = prev_log[selected_columns]

    case_ids = None
    if case_ids_path:
        with open(case_ids_path) as f:
            case_ids = [line.strip() for line in f if line.strip()]
        print(f"Restricting test log to {len(case_ids)} case ids from {case_ids_path}")

    return clean_prev_log, case_ids


def reset_output_folder(folder: Path) -> None:
    """Create `folder` and delete the CSVs a previous run left in it.

    The diagnostic CSVs (sim_<i>_unreachable_recommendations.csv,
    excluded_no_recommendation.csv, ...) are written only when there is something
    to report, so without this a stale one from an earlier run would survive next
    to the fresh sim_<i>.csv files -- and 5a_build_evaluation_tables.py reads every
    sim_*_unreachable_recommendations.csv it finds to exclude runs.
    """
    folder.mkdir(parents=True, exist_ok=True)
    for f in folder.glob("*.csv"):
        f.unlink()


def save_engine_diagnostics(sim_engine, sim_folder: Path, run_index: int) -> None:
    """Persist the SimulatorEngine's post-run diagnostics as CSVs next to sim_<run_index>.csv
    (when non-empty), and print a terse case-count summary.

    - last_unreachable_recommendations: a requested recommendation could not legally be reached from the replayed prefix marking (recommendation runs only). This should be 0 for baseline, since baseline never resolves a recommendation.
    - last_runaway_cases: a case fired >= max_events_per_case simulated events without reaching the final marking and was force-truncated by SimulatorEngine.apply()'s safety valve. Should be 0: every prefix marking is now reconstructed via alignment, which is always legally reachable, and the net is a sound workflow net -- so every case is structurally guaranteed to be able to complete.
    - last_non_fitting_prefixes: the net cannot replay the historical prefix for a case exactly, and the alignment used instead needed at least one "log move" (a logged activity the model could not explain at all). Saved for reference only, not printed -- it does not affect completability.
    - last_model_inserted_activities: the historical prefix for a case needed at least one visible activity inserted by the model that is not actually present in the log (the model considers it a necessary step the log just didn't record). Never written to the output log; does affect that case's activity-history counts going forward.
    - last_ambiguous_prefixes: the net replays the historical prefix exactly, but more than one marking is consistent with it; the first in a deterministic order was used.

    Args:
        sim_engine: the SimulatorEngine instance that just completed a run.
        sim_folder: output folder for this method's simulation results.
        run_index: 1-based index of the run just completed.
    """
    diagnostics = [
        ("last_unreachable_recommendations", "unreachable_recommendations"),
        ("last_runaway_cases", "runaway_cases"),
        ("last_non_fitting_prefixes", "non_fitting_prefixes"),
        ("last_model_inserted_activities", "model_inserted_activities"),
        ("last_ambiguous_prefixes", "ambiguous_prefixes"),
    ]
    for attr_name, file_suffix in diagnostics:
        records = getattr(sim_engine, attr_name, [])
        if records:
            out_path = sim_folder / f"sim_{run_index}_{file_suffix}.csv"
            pd.DataFrame(records).to_csv(out_path, index=False)

    print(f"Unreachable recommendations: {len(sim_engine.last_unreachable_recommendations)}")
    print(f"Interrupted cases: {len(sim_engine.last_runaway_cases)}")
    print(f"Cases with model-inserted activities: {len(sim_engine.last_model_inserted_activities)}")
    if sim_engine.last_time_first_stats:
        st = sim_engine.last_time_first_stats
        print(f"Time-first steps: {st['time_first_steps']} (fallback to per-transition weights: {st['fallback_steps']}) | "
              f"first events conditioned on the idle time: {st['idle_conditioned']} | "
              f"first events of cases busy at the split (start before it, end after it): {st.get('busy_conditioned', 0)} | "
              f"activities in progress completed first: {st['running_completed']} (not reachable: {st['running_unreachable']})")


def load_running_activities(case_study: str, split_time: pd.Timestamp) -> dict:
    """Activities in progress at the split: started by split_time and not completed by then.

    Only what is known at the split is returned -- activity, resource and start; the end of the
    activity (in test_data.csv) is used only to tell that it had not ended yet. A case with an
    activity in progress is not idle at the split: the simulator completes that activity first.

    Returns:
        {case id (str): (activity, resource, start)}, the earliest-started one if several.
    """
    cols = [CASE_ID_NAME, ACTIVITY_COLUMN_NAME, RESOURCE_COLUMN_NAME, START_DATE_NAME, END_DATE_NAME]
    case_dir = paths.preprocessing_dir(case_study)
    df = pd.read_csv(case_dir / "test_data.csv", usecols=cols, dtype={CASE_ID_NAME: str, RESOURCE_COLUMN_NAME: str})
    df[START_DATE_NAME] = pd.to_datetime(df[START_DATE_NAME], format="mixed")
    df[END_DATE_NAME] = pd.to_datetime(df[END_DATE_NAME], format="mixed")
    # only the cases that have a prefix (a test case with no event completed by the split is not simulated)
    prefix_ids = set(pd.read_csv(case_dir / "test_log.csv", usecols=[CASE_ID_NAME], dtype={CASE_ID_NAME: str})[CASE_ID_NAME])
    df = df[df[CASE_ID_NAME].isin(prefix_ids)
            & (df[START_DATE_NAME] <= split_time) & (df[END_DATE_NAME] > split_time)].sort_values([CASE_ID_NAME, START_DATE_NAME])
    first = df.groupby(CASE_ID_NAME).first()
    running = {cid: (r[ACTIVITY_COLUMN_NAME], r[RESOURCE_COLUMN_NAME], r[START_DATE_NAME]) for cid, r in first.iterrows()}
    print(f"Activities in progress at the split: {len(running)} of {len(prefix_ids)} test cases")
    return running


def run_simulation_batch(sim_engine: SimulatorEngine, log_input: pd.DataFrame, out_folder: Path, n_sim: int, label: str = "", resume_time: Optional[pd.Timestamp] = None, running_activities: Optional[dict] = None, busy_at_split: Optional[set] = None) -> None:
    """Run SimulatorEngine.apply() n_sim times against the same input log, saving each run's result and diagnostics. Shared by the baseline and the recommendation ranks.

    Args:
        sim_engine: the SimulatorEngine to run.
        log_input: the prev_log to pass to sim_engine.apply() on every run.
        out_folder: where to save sim_<i>.csv and its diagnostic CSVs.
        n_sim: number of simulation runs to perform.
        label: short prefix identifying which scenario is running (e.g.
            "BASELINE" or "EXHAUSTIVE rank 2/5"), printed with every run so
            it's obvious which rank a given log line belongs to. Optional.
        resume_time: the split time the prefixes were cut at; each continuation starts
            no earlier than this (see SimulatorEngine.apply). Optional.
        running_activities: activities in progress at the split ({case id: (activity, resource, start)}); passed through to SimulatorEngine.apply. Optional.
        busy_at_split: ids of the cases with an activity in progress at the split, used without knowing which activity; passed through to SimulatorEngine.apply. Optional.
    """
    prefix = f"[{label}] " if label else ""
    for i in range(n_sim):
        run_start = datetime.now()
        print(f"{prefix}Starting run {i + 1}/{n_sim} at {run_start.strftime('%Y-%m-%d %H:%M:%S')}")
        sim_log = sim_engine.apply(prev_log=log_input, resume_time=resume_time, running_activities=running_activities, busy_at_split=busy_at_split)
        sim_log = sim_log.sort_values(by=["case:concept:name", "time:timestamp"])
        out_path = out_folder / f"sim_{i + 1}.csv"
        sim_log.to_csv(out_path, index=False)
        save_engine_diagnostics(sim_engine, out_folder, i + 1)


def run_baseline_simulation(sim_engine: SimulatorEngine, clean_prev_log: pd.DataFrame, case_ids: Optional[List[str]], case_study: str, n_sim: int, resume_time: Optional[pd.Timestamp] = None, running_activities: Optional[dict] = None, busy_at_split: Optional[set] = None) -> None:
    """Run the baseline scenario (no recommendations applied) n_sim times and save the results under outputs/4_simulation/<case_study>/baseline/.

    Every case is given a sentinel "no recommendation" value, so the simulator never resolves an actual recommendation and simply continues each case probabilistically.

    Args:
        sim_engine: the SimulatorEngine to run.
        clean_prev_log: the case-specific-columns-only test log.
        case_ids: optional case id filter.
        case_study: name of the case study.
        n_sim: number of simulation runs to perform.
        resume_time: the split time; passed through to run_simulation_batch. Optional.
        running_activities: activities in progress at the split ({case id: (activity, resource, start)}); passed through to SimulatorEngine.apply. Optional.
        busy_at_split: ids of the cases with an activity in progress at the split, used without knowing which activity; passed through to SimulatorEngine.apply. Optional.
    """
    print("=== STARTING BASELINE SIMULATION ===")
    baseline_folder = paths.simulation_runs_dir(case_study)
    reset_output_folder(baseline_folder)

    sentinel_act = f"__NO_RECOMMENDATION__{uuid.uuid4().hex}"
    baseline_recommendations = {
        case_id: {"act": sentinel_act, "res": None}
        for case_id in clean_prev_log["case:concept:name"].unique()
    }
    log_baseline = build_recommender_df(clean_prev_log.copy(), baseline_recommendations)
    log_baseline["start:timestamp"] = pd.to_datetime(log_baseline["start:timestamp"], format="mixed")
    log_baseline["time:timestamp"] = pd.to_datetime(log_baseline["time:timestamp"], format="mixed")
    if case_ids:
        log_baseline = log_baseline[log_baseline["case:concept:name"].isin(case_ids)]

    run_simulation_batch(sim_engine, log_baseline, baseline_folder, n_sim, label="BASELINE", resume_time=resume_time, running_activities=running_activities, busy_at_split=busy_at_split)

    print("Baseline simulation finished successfully!\n")


def _simulate_recommendation_file(
    sim_engine: SimulatorEngine,
    csv_path: Path,
    sim_folder: Path,
    case_study: str,
    clean_prev_log: pd.DataFrame,
    case_ids: Optional[List[str]],
    n_sim: int,
    label: str = "",
    resume_time: Optional[pd.Timestamp] = None,
    running_activities: Optional[dict] = None,
    busy_at_split: Optional[set] = None,
) -> None:
    """Load one recommendations CSV, merge it with the test log, and run n_sim simulations, saving the results under sim_folder.

    Cases with no recommendation (missing Next_activity/Next_resource) are NOT
    filled in with what actually happened historically -- simulation exists
    precisely so we don't need to know that. Instead, they are excluded from
    this simulation run (the simulator would otherwise silently drop them
    from the output anyway -- it only simulates cases where
    recommendation:act/res are not both null, see prosit/simulator.py's
    `cases_prefixes` filtering in SimulatorEngine.apply()), and reported both
    on stdout and as excluded_no_recommendation.csv under sim_folder, so the
    exclusion is visible rather than silent. This means the recommender found
    no valid next action for them at all (empty possible-activities set --
    the case's window was never a training state -- or empty
    Pareto front); it's a genuine cold-start gap in the training data, not
    something simulating around it can fix.

    Args:
        sim_engine: the SimulatorEngine to run.
        csv_path: path to the recommendations CSV (case:concept:name, Next_activity, Next_resource).
        sim_folder: where to save sim_<i>.csv and its diagnostic CSVs.
        case_study: name of the case study.
        clean_prev_log: the case-specific-columns-only test log.
        case_ids: optional case id filter.
        n_sim: number of simulation runs to perform.
        label: short prefix identifying which scenario is running (e.g.
            "EXHAUSTIVE rank 2/5"), printed on every log line and passed
            through to run_simulation_batch. Optional.
        resume_time: the split time; passed through to run_simulation_batch. Optional.
        running_activities: activities in progress at the split ({case id: (activity, resource, start)}); passed through to SimulatorEngine.apply. Optional.
        busy_at_split: ids of the cases with an activity in progress at the split, used without knowing which activity; passed through to SimulatorEngine.apply. Optional.

    Raises:
        ValueError: if case_ids filtering leaves no matching rows.
    """
    prefix = f"[{label}] " if label else ""
    print(f"{prefix}Loading recommendations: {csv_path}")
    # Next_activity/Next_resource forced to str at read time: with missing values present (some
    # cases have no recommendation at this rank) and numeric-looking resource ids (e.g. BPI12's),
    # pandas would otherwise infer that column as float64, silently mangling ids like "10629" into
    # "10629.0" -- which then doesn't match any key in the simulator's sampled_waiting_times dict
    # (built from the raw .xes log, where resource ids are plain strings) and crashes with a KeyError.
    rec_df = pd.read_csv(csv_path, dtype={CASE_ID_NAME: str, "Next_activity": str, "Next_resource": str})

    missing_mask = rec_df["Next_activity"].isna() | rec_df["Next_resource"].isna()
    if missing_mask.any():
        excluded_ids = rec_df.loc[missing_mask, CASE_ID_NAME].tolist()
        print(
            f"{prefix}WARNING: {len(excluded_ids)} case(s) have no recommendation "
            f"(missing Next_activity/Next_resource) in {csv_path} -- excluding "
            f"them from this simulation run instead of simulating them. "
            f"Affected case ids: {excluded_ids[:20]}" + (" ..." if len(excluded_ids) > 20 else "")
        )
        sim_folder.mkdir(parents=True, exist_ok=True)
        excluded_path = sim_folder / "excluded_no_recommendation.csv"
        pd.DataFrame({CASE_ID_NAME: excluded_ids}).to_csv(excluded_path, index=False)
        print(f"{prefix}Saved excluded case ids to {excluded_path}")
        rec_df = rec_df.loc[~missing_mask].reset_index(drop=True)

    current_prev_log = clean_prev_log.copy()
    if case_study in config.BPI12_DTYPES_CASE_STUDIES:
        print(f"{prefix}Applying BPI12 specific data type conversions...")
        rec_df = convert_dtypes_bpi12(rec_df, "simulation_prep")
        current_prev_log = convert_dtypes_bpi12(current_prev_log, "simulation")

    # Keep case-id dtype consistent across logs/recommendations/filters.
    rec_df[CASE_ID_NAME] = rec_df[CASE_ID_NAME].astype(str)
    current_prev_log[CASE_ID_NAME] = current_prev_log[CASE_ID_NAME].astype(str)

    print(f"{prefix}Building recommendations dataframe...")
    recommendations = {
        row[CASE_ID_NAME]: {"act": row["Next_activity"], "res": row["Next_resource"]}
        for _, row in rec_df.iterrows()
    }
    log_rec = build_recommender_df(current_prev_log, recommendations)
    log_rec["start:timestamp"] = pd.to_datetime(log_rec["start:timestamp"], format="mixed")
    log_rec["time:timestamp"] = pd.to_datetime(log_rec["time:timestamp"], format="mixed")

    if case_ids:
        str_case_ids = [str(c) for c in case_ids]
        log_rec = log_rec[log_rec[CASE_ID_NAME].isin(str_case_ids)]
        if log_rec.empty:
            raise ValueError(
                "No matching rows after --case_ids filtering. "
                "Check case-id dtype/content and input file values."
            )

    sim_folder.mkdir(parents=True, exist_ok=True)
    run_simulation_batch(sim_engine, log_rec, sim_folder, n_sim, label=label, resume_time=resume_time, running_activities=running_activities, busy_at_split=busy_at_split)


def run_recommendation_simulations(
    sim_engine: SimulatorEngine,
    case_study: str,
    clean_prev_log: pd.DataFrame,
    case_ids: Optional[List[str]],
    n_sim: int,
    k: int = 1,
    resume_time: Optional[pd.Timestamp] = None,
    running_activities: Optional[dict] = None,
    busy_at_split: Optional[set] = None,
) -> None:
    """Run the recommendations of every rank n_sim times, saving the results under outputs/4_simulation/<case_study>/exhaustive/<rank>/.

    k is the number of diverse recommendations per case produced upstream
    (see select_top_k_pareto_actions / compute_recommendations_top_k /
    run_experiment_top_k). For each rank in 1..k, this loads
    `recommendations_{case_study}_exhaustive_top{rank}of{k}.csv` and saves
    results under outputs/4_simulation/<case_study>/exhaustive/<rank>/ -- one
    subfolder per rank, so runs don't overwrite each other.

    Each rank is independent: a missing file for one
    rank only skips that rank (with a warning), it doesn't stop the others.
    Cases with no recommendation at all within a loaded file are excluded
    from that simulation run (not filled in with historical fallback, not a
    hard failure) -- see _simulate_recommendation_file.

    Args:
        sim_engine: the SimulatorEngine to run.
        case_study: name of the case study.
        clean_prev_log: the case-specific-columns-only test log.
        case_ids: optional case id filter.
        n_sim: number of simulation runs to perform per rank.
        k: number of recommendation ranks to simulate. Defaults to 1.
        resume_time: the split time; passed through to run_simulation_batch. Optional.
        running_activities: activities in progress at the split ({case id: (activity, resource, start)}); passed through to SimulatorEngine.apply. Optional.
        busy_at_split: ids of the cases with an activity in progress at the split, used without knowing which activity; passed through to SimulatorEngine.apply. Optional.

    Raises:
        ValueError: if k < 1, or if case_ids filtering leaves no matching
            rows for a rank.
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}.")

    print(f"=== STARTING {METHOD.upper()} SIMULATION (k={k}) ===")

    for rank in range(1, k + 1):
        csv_path = paths.recommendation_file(case_study, rank, k)
        sim_folder = paths.simulation_runs_dir(case_study, rank)
        rank_label = f"{METHOD.upper()} rank {rank}/{k}"

        print(f"--- {rank_label} ---")

        if not csv_path.exists():
            print(f"WARNING: Recommendation file {csv_path} not found. Skipping {rank_label}.")
            print("-" * 50)
            continue

        reset_output_folder(sim_folder)
        _simulate_recommendation_file(
            sim_engine, csv_path, sim_folder, case_study, clean_prev_log, case_ids, n_sim,
            label=rank_label, resume_time=resume_time, running_activities=running_activities, busy_at_split=busy_at_split,
        )

        print(f"{rank_label} simulation finished successfully!\n")


def _read_diagnostic(folder: Path, run_index: int, suffix: str) -> pd.DataFrame:
    """sim_<run_index>_<suffix>.csv as written by save_engine_diagnostics (empty frame when absent: it is
    written only when there is something to report)."""
    path = folder / f"sim_{run_index}_{suffix}.csv"
    if not path.exists():
        return pd.DataFrame(columns=[CASE_ID_NAME])
    return pd.read_csv(path, dtype={CASE_ID_NAME: str})


def write_simulation_summary(case_study: str, k: int, out_path: Path, method: str = METHOD) -> None:
    """Summary of the simulations of a case study, rebuilt from what is on disk under
    outputs/4_simulation/<case_study>/ (baseline/ and exhaustive/<rank>/) and outputs/3_recommendations/.

    For every scenario: how many test cases are simulated (a rank only simulates the cases with a
    recommendation at that rank), and in how many the recommendation could not be applied
    ("unreachable": not enabled and not reachable through silent transitions from the replayed prefix
    marking). Such a case is not stopped: the simulator drops the recommendation and continues it as a
    free simulation, and 5a_build_evaluation_tables.py excludes that run of that case. So a case is lost for
    step 5 only when its recommendation is unreachable in EVERY run.
    """
    test_cases = pd.read_csv(paths.preprocessing_dir(case_study) / "test_log.csv", usecols=[CASE_ID_NAME],
                             dtype={CASE_ID_NAME: str})[CASE_ID_NAME].nunique()
    scenarios = [("baseline", paths.simulation_runs_dir(case_study), None)] + [
        (f"rank {r}/{k}", paths.simulation_runs_dir(case_study, r), paths.recommendation_file(case_study, r, k))
        for r in range(1, k + 1)
    ]

    rows, reasons, activities, notes = [], [], [], []
    for name, folder, rec_path in scenarios:
        n_sim = 0
        while (folder / f"sim_{n_sim + 1}.csv").exists():
            n_sim += 1
        if n_sim == 0:
            notes.append(f"{name}: no simulation found in {folder}")
            continue
        # the simulated cases of a rank are those with a recommendation at that rank: sim_<i>.csv also
        # holds the unchanged prefixes of the others, which the simulator does not continue
        if rec_path is not None and rec_path.exists():
            rec = pd.read_csv(rec_path, dtype=str)
            simulated = int((rec["Next_activity"].notna() & rec["Next_resource"].notna()).sum())
        else:
            simulated = test_cases

        unreach = [_read_diagnostic(folder, i, "unreachable_recommendations") for i in range(1, n_sim + 1)]
        per_run = [set(u[CASE_ID_NAME]) for u in unreach]
        n_per_run = [len(s) for s in per_run]
        ever = set().union(*per_run)
        always = set.intersection(*per_run) if per_run else set()
        lost_runs = sum(n_per_run)
        rows.append({
            "scenario": name,
            "runs": n_sim,
            "simulated": simulated,
            "% of test": f"{100 * simulated / test_cases:.1f}",
            "unreach./run (mean)": f"{np.mean(n_per_run):.1f}",
            "min-max": f"{min(n_per_run)}-{max(n_per_run)}",
            "unreach. >=1 run": len(ever),
            "unreach. all runs": len(always),
            "% case-runs usable": f"{100 * (1 - lost_runs / (simulated * n_sim)):.1f}" if simulated else "n/a",
            "cases usable (step 5)": simulated - len(always),
            "runaway/run": f"{np.mean([len(_read_diagnostic(folder, i, 'runaway_cases')) for i in range(1, n_sim + 1)]):.1f}",
            "non-fitting prefixes": len(_read_diagnostic(folder, 1, "non_fitting_prefixes")),
            "inserted act.": len(_read_diagnostic(folder, 1, "model_inserted_activities")),
            "ambiguous": len(_read_diagnostic(folder, 1, "ambiguous_prefixes")),
        })
        if lost_runs:
            allu = pd.concat(unreach, ignore_index=True)
            for reason, d in allu.groupby("reason"):
                reasons.append({"scenario": name, "reason": reason, "cases (>=1 run)": d[CASE_ID_NAME].nunique(),
                                "case-runs": len(d)})
            first = allu.drop_duplicates(CASE_ID_NAME)
            for act, n in first["recommendation:act"].value_counts().head(5).items():
                activities.append({"scenario": name, "recommended activity": act, "unreachable cases": n})

    lines = ["=" * 110, f"SIMULATION SUMMARY - {case_study} ({method})",
             f"Written by 4b_simulate.py - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
             f"Test cases (prefixes in test_log.csv): {test_cases}", "=" * 110,
             "simulated          : test cases with a recommendation at this rank (step 3): only these are continued",
             "                     by the simulator (all of them for the baseline). % of test: share of the test cases.",
             "unreach./run       : cases whose recommendation could not be applied in a run (not enabled and not",
             "                     reachable through silent transitions from the replayed prefix). The case is NOT",
             "                     stopped: it continues without the recommendation, and step 5 drops that run.",
             "unreach. all runs  : cases unreachable in every run -> no usable run, excluded from step 5.",
             "% case-runs usable : (simulated cases x runs - unreachable case-runs) / (simulated cases x runs).",
             "runaway/run        : cases truncated by the event cap (should be 0).",
             "non-fitting / inserted act. / ambiguous: prefix replay diagnostics of run 1 (properties of the prefixes).",
             ""]
    if rows:
        lines += ["(a) Cases simulated and recommendations not applicable", pd.DataFrame(rows).to_string(index=False), ""]
    if reasons:
        lines += ["(b) Unreachable recommendations by reason", pd.DataFrame(reasons).to_string(index=False), ""]
    if activities:
        lines += ["(c) Most frequent unreachable recommended activities (cases, >=1 run)",
                  pd.DataFrame(activities).to_string(index=False), ""]
    lines += notes
    paths.ensure_dir(out_path.parent)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"Saved {out_path}")


def main():
    args = parse_args()

    summary_path = paths.simulation_summary(args.case_study)

    if args.summary_only:
        write_simulation_summary(args.case_study, args.k, summary_path)
        return

    sim_engine = setup_simulator(args.case_study, args.legacy_routing, args.petri_net)
    sim_engine.recommendation_wait = args.recommendation_wait
    if not args.legacy_routing:
        print(f"Wait before a recommended activity: {args.recommendation_wait}\n")
    clean_prev_log, case_ids = load_inputs(args.case_study, args.case_ids)
    split_time = load_split_time(args.case_study)
    resume, running, busy = None, None, None
    if args.decision_at_split or args.complete_running_activities:
        resume = split_time
        if args.complete_running_activities and not args.legacy_routing:
            # behaviour before 2026-10-07: activities in progress at the split completed first
            running = load_running_activities(args.case_study, split_time)
        elif not args.legacy_routing:
            # only the FACT that a case is busy at the split is used, not which activity
            busy = set(load_running_activities(args.case_study, split_time))
    else:
        # default: the decision is taken right after the last activity completed before the split -- exactly the
        # information the recommender has -- and the continuation is simulated from there with no constraint;
        # t_split only selects the test prefixes
        print("Decision right after the last completed activity of each prefix: no constraint from the split time.")

    run_baseline_simulation(sim_engine, clean_prev_log, case_ids, args.case_study, args.n_sim, resume_time=resume, running_activities=running, busy_at_split=busy)
    run_recommendation_simulations(sim_engine, args.case_study, clean_prev_log, case_ids, args.n_sim, args.k, resume_time=resume, running_activities=running, busy_at_split=busy)
    write_simulation_summary(args.case_study, args.k, summary_path)


if __name__ == "__main__":
    main()
