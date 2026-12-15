"""Step 3: top-k recommendations (exhaustive Pareto search) for every running test case.

For every case of the test set (test_log_with_last_act.csv: the last event of each prefix at t_split) the candidate
(next activity, resource) pairs come from the transition system of the training log (window of window_size
activities, rare next activities and resources removed); each is scored by the two predictive models of step 2,
filtered by confidence against the "no recommendation" baseline (gamma_cls / gamma_reg), and the 2-D Pareto front
(outcome max, remaining time min) is reduced to k diverse points by p-dispersion. Rank j of every case goes to
outputs/3_recommendations/<case_study>/recommendations_<case_study>_exhaustive_top<j>of<k>.csv.

Usage (from the repository root):
    python pipeline/3_recommendations/3a_recommend.py --case_study BAC --window_size 5 --k 5 --gamma_cls 0.5 --gamma_reg 0.5
    python pipeline/3_recommendations/3a_recommend.py --case_study BPI12 --rebuild-cache
"""
import pandas as pd
import numpy as np
import argparse
import time
from typing import Dict, Any, List, Optional

# Local imports
from common import config, paths
from preprocessing.pre_processing_functions import convert_dtypes_bpi12
from recommender.recommendation_functions import (
    compute_recommendations_top_k,
    act_with_res_func,
    next_possible_activities,
    build_query_instances,
    build_no_recommendation_baseline_instances)

from preprocessing.get_features import load_case_study, get_case_study_features
from recommender.setup_cache import get_transition_graph
from recommender.transition_system import resource_counts_by_window

# Suppress all warnings
import warnings
warnings.filterwarnings("ignore")

case_id_name = config.case_id_name
activity_column_name = config.activity_column_name
resource_column_name = config.resource_column_name


def run_experiment_top_k(
    case_study: str,
    window_size: int = 5,
    random_state: Optional[int] = 1234,
    k: int = 5,
    rebuild_cache: bool = False,
    gamma_cls: float = 0.5,
    gamma_reg: float = 0.5,
    min_next_share: float = 0.01,
    min_res_share: float = 0.05,
) -> List[Dict[Any, Any]]:
    """
    Selects up to k diverse Pareto-optimal (activity, resource) pairs per case
    (compute_recommendations_top_k, max-min / p-dispersion selection) and saves
    k separate recommendation files, one per rank.

    Parameters
    ----------
    k : int
        Number of diverse recommendations to select per case. Defaults to 5.

    Returns
    -------
    list of dict
        recommendations_list of length k; its j-th dict is the recommendations
        dictionary {case_id: (next_activity, next_resource)} for the j-th selected pair.
    """

    np.random.seed(random_state if random_state is not None else 1234)

    t0 = time.time()

    # -------------------------
    # Load and preprocess data
    # -------------------------
    print("Loading data...")
    train_data, test_data, test_log = load_case_study(case_study)

    if case_study in config.BPI12_DTYPES_CASE_STUDIES:
        train_data = convert_dtypes_bpi12(train_data, "experiment")
        test_data  = convert_dtypes_bpi12(test_data, "experiment")
        test_log  = convert_dtypes_bpi12(test_log, "experiment")

    # -------------------------
    # Features and models
    # -------------------------
    print("Getting features...")
    (
        predictive_outcome_model,
        predictive_time_model,
        case_id_name_local,
        activity_column_name_local,
        resource_column_name_local,
        continuous_features,
        categorical_features,
        columns_to_remove,
    ) = get_case_study_features(case_study)

    # Keep local overrides in case they differ per case study
    global case_id_name, activity_column_name, resource_column_name
    case_id_name = case_id_name_local
    activity_column_name = activity_column_name_local
    resource_column_name = resource_column_name_local

    # -------------------------
    # Transition system (cached on disk per case study + window size)
    # -------------------------
    transition_graph = get_transition_graph(
        case_study,
        train_data,
        case_id_name=case_id_name,
        activity_column_name=activity_column_name,
        window_size=window_size,
        rebuild=rebuild_cache,
        min_next_share=min_next_share,
    )

    # -------------------------
    # Activity-resource map
    # -------------------------
    print("Building activity -> resources map...")
    act_with_res = act_with_res_func(train_data, activity_column_name, resource_column_name)
    # candidate resources of each next activity restricted per case to the frequent ones after its window
    # (recommender/transition_system.filter_rare_resources)
    resource_counts = None
    if min_res_share > 0:
        resource_counts = resource_counts_by_window(train_data, case_id_name, activity_column_name,
                                                    resource_column_name, window_size)
        print(f"Candidate resources: at least {min_res_share:.1%} of a (window -> activity) in training "
              f"(the most frequent always kept)")

    # -------------------------
    # Forbidden activities map
    # -------------------------
    forbidden_map = config.FORBIDDEN_ACTIVITIES

    # -------------------------
    # Prepare query instances + confidence-as-KPI baseline instances
    # -------------------------
    print("Preparing query instances...")
    query_instances_by_case = build_query_instances(
            test_data, case_id_name
        )  # Using test data with last row only

    # The "no recommendation" baseline for the confidence-as-KPI filter: the SAME query instance the candidates are
    # evaluated on, with NEXT_ACTIVITY/NEXT_RESOURCE set to NO_NEXT_TOKEN (see
    # build_no_recommendation_baseline_instances). It exists for every case,
    # including traces with a single event.
    baseline_instances_by_case = build_no_recommendation_baseline_instances(query_instances_by_case)

    print(f"Setup done in {time.time() - t0:.2f}s.\n")

    # -------------------------
    # Generate top-k recommendations
    # -------------------------
    paths.ensure_dir(paths.recommendations_dir(case_study))

    print(
        f"Running top-{k} {config.METHOD} approach | "
        f"case study: {case_study} | "
        f"WINDOW_SIZE: {window_size}"
    )
    print(f"Generating top-{k} recommendations...")
    recommendations_list, _, _ = compute_recommendations_top_k(
        test_log=test_log,
        test_data=test_data,
        case_study=case_study,
        case_id_name=case_id_name,
        activity_column_name=activity_column_name,
        transition_graph=transition_graph,
        window_size=window_size,
        forbidden_map=forbidden_map,
        predictive_outcome_model=predictive_outcome_model,
        predictive_time_model=predictive_time_model,
        act_with_res=act_with_res,
        query_instances_by_case=query_instances_by_case,
        k=k,
        baseline_instances_by_case=baseline_instances_by_case,
        resource_counts=resource_counts,
        min_res_share=min_res_share,
        gamma_cls=gamma_cls,
        gamma_reg=gamma_reg,
    )

    for rank, recommendations in enumerate(recommendations_list, start=1):
        filename = paths.recommendation_file(case_study, rank, k)
        rec_df = pd.DataFrame.from_dict(
            recommendations, orient="index", columns=["Next_activity", "Next_resource"]
        ).reset_index().rename(columns={"index": "case:concept:name"})
        rec_df.to_csv(filename, index=False)
        print(f"Saved rank {rank}/{k} results to {filename}")

    print(f"Done in {time.time() - t0:.2f}s total")

    return recommendations_list


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Step 3: top-k recommendations (exhaustive Pareto search) for the test cases of a case study."
    )
    parser.add_argument(
        "--case_study",
        type=str,
        required=True,
        help="Specify the case study (e.g. 'BAC').",
    )
    parser.add_argument(
        "--window_size",
        type=int,
        default=5,
        help="Window size for the transition system (default: 5).",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=5,
        help="Number of top-k recommendations to select (default: 5).",
    )
    parser.add_argument(
        "--random_state",
        type=int,
        default=1234,
        help="Random seed for numpy (default: 1234).",
    )
    parser.add_argument(
        "--rebuild-cache",
        dest="rebuild_cache",
        action="store_true",
        help="Force recomputing the (cached) transition system instead of loading it.",
    )
    parser.add_argument(
        "--gamma_cls",
        type=float,
        default=0.5,
        help="Confidence-as-KPI threshold: minimum "
             "required P(candidate outcome beats the no-recommendation baseline) "
             "for a candidate to survive the pre-Pareto filter (default: 0.5).",
    )
    parser.add_argument(
        "--gamma_reg",
        type=float,
        default=0.5,
        help="Confidence-as-KPI threshold: minimum "
             "required P(candidate remaining time beats the no-recommendation "
             "baseline) for a candidate to survive the pre-Pareto filter (default: 0.5).",
    )

    parser.add_argument(
        "--min_next_share",
        type=float,
        default=0.01,
        help="Candidate next activities must have followed the current window (last <= window_size activities) in "
             "at least this share of its occurrences in the training log; rarer ones are not recommended "
             "(default: 0.01; 0 keeps every observed next activity, the behaviour before 2026-10-08).",
    )
    parser.add_argument(
        "--min_res_share",
        type=float,
        default=0.05,
        help="Candidate resources of a next activity must have done it after the current window in at least this "
             "share of its occurrences in the training log; the most frequent one is always kept (default: 0.05; "
             "0 keeps every resource that ever did the activity, the behaviour before 2026-10-21).",
    )

    args = parser.parse_args()

    run_experiment_top_k(
        case_study=args.case_study,
        window_size=args.window_size,
        random_state=args.random_state,
        k=args.k,
        rebuild_cache=args.rebuild_cache,
        gamma_cls=args.gamma_cls,
        gamma_reg=args.gamma_reg,
        min_next_share=args.min_next_share,
        min_res_share=args.min_res_share,
    )
