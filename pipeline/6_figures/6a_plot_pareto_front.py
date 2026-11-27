"""Step 6a: visualise the Pareto search of the recommender (step 3) for one case.

Scores every valid (activity, resource) pair on two objectives -- outcome probability
(max) and predicted remaining time in days (min) -- filters them by confidence against a
"no recommendation" baseline (gamma_cls/gamma_reg, the same confidence-as-KPI
filter as recommender/recommendation_functions.py's exhaustive_pareto_search) --
the same query instance with NEXT_ACTIVITY/NEXT_RESOURCE set to NO_NEXT_TOKEN
(see build_no_recommendation_baseline_instances) -- and
plots a single 2D scatter with four colour-coded categories: candidates
discarded by the confidence filter, candidates confident enough but not on
the Pareto front, the Pareto front itself, and the top-k pairs selected by
p-dispersion.

It needs models trained on the no-recommendation copy of the training set (2a_train_models.py).

For each case study (--case_studies, by default the four main ones) this script
picks one test-set case (either a case id passed on the command line, with a
single case study, or, by default, the case whose front has the most solutions
and the widest spread), then builds the transition system from the training log -- cached
on disk per case study + window size, see recommender/setup_cache; pass
--rebuild-cache to force a recompute.

The figures go to outputs/6_figures/pareto_front/<case_study>/ (see common/paths.py). Before plotting a case
study its old figures there are deleted, so the folder holds only the last run (--keep_old to keep them).

Example usage (from the repository root):
    python pipeline/6_figures/6a_plot_pareto_front.py
    python pipeline/6_figures/6a_plot_pareto_front.py --case_studies "BPI12_sim"
    python pipeline/6_figures/6a_plot_pareto_front.py --case_studies "BAC" --case_id 201812007319
    python pipeline/6_figures/6a_plot_pareto_front.py --k 5 --gamma_cls 0.5 --gamma_reg 0.5
"""

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
from paretoset import paretoset
import random
import time
import tqdm

from common import config, paths
from preprocessing.pre_processing_functions import convert_dtypes_bpi12, NO_NEXT_TOKEN
from predictive_models.predictive_models_functions import SECONDS_PER_DAY
from predictive_models.prediction import _to_row_df, predict_outcome_proba, predict_time_and_uncertainty
from preprocessing.get_features import load_case_study, get_case_study_features
from recommender.setup_cache import get_transition_graph
from recommender.transition_system import resource_counts_by_window
from recommender.recommendation_functions import (
    act_with_res_func,
    build_query_instances,
    build_no_recommendation_baseline_instances,
    next_possible_activities,
    candidate_resources_for_case,
    _build_valid_pairs,
    _evaluate_candidates,
    _compute_confidence_probabilities,
    _filter_by_confidence,
    select_top_k_pareto_actions,
)

import warnings
warnings.filterwarnings("ignore")

DEFAULT_CASE_STUDIES = ",".join(config.DEFAULT_CASE_STUDIES)
FIGURES_KIND = "pareto_front"


# ---------------------------------------------------------------------------
# Plotting (confidence-as-KPI filter)
# ---------------------------------------------------------------------------
def _draw_2d_confidence(ax, fig, *, discarded_x, discarded_y, confident_x, confident_y,
                         front_x, front_y, top_k_x, top_k_y, baseline_x, baseline_y,
                         gamma_cls, gamma_reg):
    """Single 2D view: outcome (max) vs predicted remaining time in days (min), four colour-coded
    categories; the ideal point is (1, 0)."""
    ax.scatter(discarded_x, discarded_y, color="lightgrey", alpha=0.65, s=35, zorder=2)
    ax.scatter(confident_x, confident_y, color="#4C72B0", alpha=0.8, s=45, zorder=3)
    ax.plot(front_x, front_y, color="#DD8452", linestyle="--", alpha=0.5, zorder=4)
    ax.scatter(front_x, front_y, color="#DD8452", s=90, edgecolors="black",
               linewidths=1.2, zorder=5)
    ax.scatter(top_k_x, top_k_y, facecolors="none", edgecolors="crimson", marker="P",
               s=190, linewidths=1.9, zorder=8)
    ax.scatter(1.0, 0.0, color="green", marker="X", s=110, zorder=10)  # ideal point: outcome 1, time 0
    ax.scatter(baseline_x, baseline_y, color="black", marker="D", s=110,
               edgecolors="white", linewidths=0.8, zorder=10)
    ax.set_xlabel("Predicted Outcome (Probability, Maximize)")
    ax.set_ylabel("Predicted Remaining Time (days, Minimize)")
    ax.set_title(
        f"Confidence-as-KPI filtered Pareto front (exhaustive)\n"
        f"gamma_cls={gamma_cls}   gamma_reg={gamma_reg}",
        fontsize=11,
    )
    ax.grid(True, linestyle=":", alpha=0.7)

    all_x = np.concatenate([discarded_x, confident_x, front_x, [baseline_x]])
    all_y = np.concatenate([discarded_y, confident_y, front_y, [baseline_y]])
    plot_x_min, plot_x_max = float(np.min(all_x)), float(np.max(all_x))
    plot_y_min, plot_y_max = float(np.min(all_y)), float(np.max(all_y))
    margin_x = (plot_x_max - plot_x_min) * 0.05 if plot_x_max != plot_x_min else 0.05
    margin_y = (plot_y_max - plot_y_min) * 0.05 if plot_y_max != plot_y_min else 0.05
    ax.set_xlim(min(plot_x_min - margin_x, -0.05), max(plot_x_max + margin_x, 1.05))
    ax.set_ylim(min(plot_y_min, 0.0) - margin_y, plot_y_max + margin_y)  # days: from the ideal 0 upwards


def _run_and_plot_exhaustive(
    *, case_study, target_case_id, query_instance, valid_pairs,
    baseline_row, predictive_outcome_model, predictive_time_model,
    gamma_cls, gamma_reg, k, save_dir,
):
    """Scores every valid pair on 2 objectives (outcome: max,
    remaining time in days: min), filters by confidenceagainst the baseline -- the query
    instance with NEXT_ACTIVITY/NEXT_RESOURCE set to NO_NEXT_TOKEN, see
    build_no_recommendation_baseline_instances -- and plots ALL evaluated candidates in four
    colour-coded categories: discarded by the confidence filter, confident
    but not on the front, the Pareto front, and the top-k p-dispersion
    selection -- the same _compute_confidence_probabilities /
    _filter_by_confidence building blocks
    recommender.recommendation_functions.exhaustive_pareto_search() uses."""
    print("\nRunning method: EXHAUSTIVE...")
    t_start = time.time()

    all_evals = _evaluate_candidates(valid_pairs, query_instance, predictive_outcome_model, predictive_time_model)
    all_x = all_evals[:, 0]
    all_y = all_evals[:, 1] / SECONDS_PER_DAY  # the model predicts seconds; days on the plot

    baseline_row_df = _to_row_df(baseline_row)
    baseline_x = float(predict_outcome_proba(predictive_outcome_model, baseline_row_df)[0])
    baseline_time_arr, _ = predict_time_and_uncertainty(predictive_time_model, baseline_row_df)
    baseline_y = float(baseline_time_arr[0]) / SECONDS_PER_DAY

    prob_outcome_better, prob_time_better = _compute_confidence_probabilities(
        valid_pairs, baseline_row, query_instance,
        predictive_outcome_model, predictive_time_model,
    )
    keep_mask = _filter_by_confidence(prob_outcome_better, prob_time_better, gamma_cls, gamma_reg)
    elapsed_time = time.time() - t_start
    print(f"  (EXHAUSTIVE done in {elapsed_time:.4f}s)")

    discarded_mask = ~keep_mask
    survivors_idx = np.where(keep_mask)[0]

    if survivors_idx.size == 0:
        print("No candidate passed the confidence filter (gamma_cls / gamma_reg too strict). Nothing to plot.")
        return

    survivor_x = all_x[survivors_idx]
    survivor_y = all_y[survivors_idx]

    is_front = paretoset(np.column_stack([survivor_x, survivor_y]), sense=["max", "min"])
    front_x = survivor_x[is_front]
    front_y = survivor_y[is_front]
    confident_x = survivor_x[~is_front]
    confident_y = survivor_y[~is_front]

    front_order = np.argsort(front_x)
    front_x, front_y = front_x[front_order], front_y[front_order]

    # Rebuild the (act, res, outcome, time, uncertainty, prob_outcome_better,
    # prob_time_better) tuples select_top_k_pareto_actions expects, restricted
    # to the confidence-filtered survivors -- same contract as
    # exhaustive_pareto_search()'s return value.
    survivor_tuples = [
        (valid_pairs[i][0], valid_pairs[i][1], float(all_evals[i, 0]), float(all_evals[i, 1]),
         float(all_evals[i, 2]), float(prob_outcome_better[i]), float(prob_time_better[i]))
        for i in survivors_idx
    ]
    top_k_pairs = select_top_k_pareto_actions(survivor_tuples, k=k)
    pair_to_xy = {
        (act, res): (float(all_evals[i, 0]), float(all_evals[i, 1]) / SECONDS_PER_DAY)
        for i, (act, res) in enumerate(valid_pairs)
    }
    top_k_x = np.array([pair_to_xy[p][0] for p in top_k_pairs], dtype=float)
    top_k_y = np.array([pair_to_xy[p][1] for p in top_k_pairs], dtype=float)

    fig, ax = plt.subplots(figsize=(11, 9.5))
    _draw_2d_confidence(
        ax, fig,
        discarded_x=all_x[discarded_mask], discarded_y=all_y[discarded_mask],
        confident_x=confident_x, confident_y=confident_y,
        front_x=front_x, front_y=front_y,
        top_k_x=top_k_x, top_k_y=top_k_y,
        baseline_x=baseline_x, baseline_y=baseline_y,
        gamma_cls=gamma_cls, gamma_reg=gamma_reg,
    )

    fig.suptitle(
        f"Pareto Front Analysis  |  Dataset: {case_study}  |  Case ID: {target_case_id}  |  "
        f"Method: EXHAUSTIVE  ({elapsed_time:.2f} s)",
        fontsize=12, y=0.97,
    )

    legend_handles = [
        mlines.Line2D([], [], marker="o", color="none", markerfacecolor="lightgrey",
                      markersize=8, label="Discarded (below gamma_cls / gamma_reg)"),
        mlines.Line2D([], [], marker="o", color="none", markerfacecolor="#4C72B0",
                      markersize=8, label="Confident, not on Pareto front"),
        mlines.Line2D([], [], marker="o", color="none", markerfacecolor="#DD8452",
                      markeredgecolor="black", markersize=9, label="Pareto front"),
        mlines.Line2D([], [], marker="P", color="none", markeredgecolor="crimson",
                      markerfacecolor="none", markersize=13, label=f"Top-{k} selected (p-dispersion)"),
        mlines.Line2D([], [], marker="X", color="none", markerfacecolor="green",
                      markersize=11, label="Ideal point (1, 0)"),
        mlines.Line2D([], [], marker="D", color="none", markerfacecolor="black",
                      markeredgecolor="white", markersize=9,
                      label="No recommendation (baseline)"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=3,
               frameon=True, fontsize=9, bbox_to_anchor=(0.5, 0.01))
    fig.text(
        0.5, 0.005,
        f"{len(valid_pairs)} evaluated pairs: {int(discarded_mask.sum())} discarded, "
        f"{len(confident_x)} confident (off-front), {len(front_x)} on the Pareto front, "
        f"{len(top_k_pairs)} selected.",
        ha="center", fontsize=8, style="italic",
    )

    fig.subplots_adjust(left=0.09, right=0.96, bottom=0.21, top=0.86)

    filename = f"pareto_{case_study}_{str(target_case_id).replace(':', '_')}_exhaustive.jpg"
    filepath = os.path.join(save_dir, filename)
    fig.savefig(filepath, format="jpg", dpi=300)
    plt.close(fig)
    print(f"\nFigure saved to: {filepath}")


def run_and_plot_comparison(
    case_study: str,
    target_case_id: str = None,
    window_size: int = 5,
    random_state: int = 1234,
    k: int = 5,
    gamma_cls: float = 0.5,
    gamma_reg: float = 0.5,
    rebuild_cache: bool = False,
    save_dir: str = None,
    min_next_share: float = 0.01,
    min_res_share: float = 0.05,
):
    """Run the Pareto search for one case and plot its result.

    For the chosen case the function evaluates every valid (activity, resource)
    pair, filters the candidates by confidence against the no-recommendation
    baseline (see build_no_recommendation_baseline_instances) and saves to ``save_dir``
    a single 2D view with four colour-coded categories (see _run_and_plot_exhaustive).

    Input:
        case_study: dataset name (e.g. "BAC", "BPI12", "bpi17_before").
        target_case_id: case id to analyse; if None or not present in the test
            set, the case whose Pareto front -- built on the confidence-filtered
            candidates, as in the plot -- spans the
            largest area is selected automatically.
        window_size: prefix window length used to build the transition system
            and to look up the next possible activities.
        random_state: seed for numpy / random.
        k: number of Pareto points to highlight as the top-k selection.
        gamma_cls, gamma_reg: confidence-as-KPI thresholds -- minimum required
            P(candidate beats baseline) on the outcome / time objective respectively.
        save_dir: directory where the output .jpg figure is written (created
            if missing). Defaults to outputs/6_figures/pareto_front/<case_study>/.
        min_next_share, min_res_share: as in 3a_recommend.py (rare next
            activities / rare resources of a next activity are not candidates).
    Output:
        None. The figure is written to disk and progress is printed to stdout.
        The function returns early (printing a message) if the case has no
        possible next activity, no valid action-resource pair, an empty
        Pareto set, or no candidate passes the
        confidence filter.
    """
    if save_dir is None:
        save_dir = str(paths.figures_dir(FIGURES_KIND, case_study))

    np.random.seed(random_state)
    random.seed(random_state)

    print(f"Loading data for {case_study}...")
    train_data, test_data, test_log = load_case_study(case_study)

    if case_study in config.BPI12_DTYPES_CASE_STUDIES:
        train_data = convert_dtypes_bpi12(train_data, "experiment")
        test_data  = convert_dtypes_bpi12(test_data, "experiment")
        test_log  = convert_dtypes_bpi12(test_log, "experiment")

    print("Getting features and models...")
    (
        predictive_outcome_model,
        predictive_time_model,
        case_id_name,
        activity_column_name,
        resource_column_name,
        continuous_features,
        categorical_features,
        columns_to_remove,
    ) = get_case_study_features(case_study)

    print("Building transition system and maps...")
    transition_graph = get_transition_graph(
        case_study,
        train_data,
        case_id_name=case_id_name,
        activity_column_name=activity_column_name,
        window_size=window_size,
        rebuild=rebuild_cache,
        min_next_share=min_next_share,
    )

    act_with_res = act_with_res_func(train_data, activity_column_name, resource_column_name)
    resource_counts = (resource_counts_by_window(train_data, case_id_name, activity_column_name, resource_column_name,
                                                 window_size) if min_res_share > 0 else None)
    forbidden_map = config.FORBIDDEN_ACTIVITIES
    forbidden = set(forbidden_map.get(case_study, []))

    query_instances_by_case = build_query_instances(test_data, case_id_name)
    # The "no recommendation" baseline for the confidence-as-KPI filter: the
    # SAME query instance the candidates are evaluated on, with NEXT_ACTIVITY/
    # NEXT_RESOURCE set to NO_NEXT_TOKEN (see
    # build_no_recommendation_baseline_instances). It exists for every case.
    baseline_instances_by_case = build_no_recommendation_baseline_instances(query_instances_by_case)
    unique_cases = pd.unique(test_data[case_id_name])

    # Automatic selection of the case whose Pareto front -- built, like the plot,
    # only on the candidates that pass the confidence filter -- spans the largest
    # area (outcome range x time range); ties broken by the number of front points.
    if target_case_id is None or target_case_id not in unique_cases:
        print("Searching for the case whose confidence-filtered Pareto front spans the largest area...")
        best_score = (-1.0, -1)
        best_case_id = None

        for cid in tqdm.tqdm(unique_cases, desc="Evaluating cases"):
            trace_df = test_log[test_log[case_id_name] == cid]
            trace_history = trace_df[activity_column_name].tolist()
            query_instance = query_instances_by_case[cid]

            poss = next_possible_activities(trace_history, transition_graph, window_size)
            poss = [a for a in poss if a not in forbidden]
            if not poss:
                continue

            case_act_with_res = candidate_resources_for_case(trace_history, poss, transition_graph, window_size,
                                                             act_with_res, resource_counts, min_res_share)
            valid_pairs = _build_valid_pairs(poss, case_act_with_res)
            n_solutions = len(valid_pairs)
            if n_solutions < 10:
                continue

            all_evals = _evaluate_candidates(valid_pairs, query_instance, predictive_outcome_model, predictive_time_model)
            all_x = all_evals[:, 0]
            all_y = all_evals[:, 1] / SECONDS_PER_DAY  # predicted remaining time in days

            try:
                prob_out, prob_time = _compute_confidence_probabilities(
                    valid_pairs, baseline_instances_by_case[cid], query_instance,
                    predictive_outcome_model, predictive_time_model,
                )
                keep = _filter_by_confidence(prob_out, prob_time, gamma_cls, gamma_reg)
                if not keep.any():
                    continue
                all_x, all_y = all_x[keep], all_y[keep]

                is_pareto = paretoset(np.column_stack((all_x, all_y)), sense=["max", "min"])
                front_x = all_x[is_pareto]
                front_y = all_y[is_pareto]

                spread_area = (np.max(front_x) - np.min(front_x)) * (np.max(front_y) - np.min(front_y))
                score = (spread_area, len(front_x))

                if score > best_score:
                    best_score = score
                    best_case_id = cid
            except Exception:
                continue

        if best_case_id is None:
            target_case_id = random.choice(unique_cases)
        else:
            target_case_id = best_case_id
        print(f"\nAutomatically selected case: {target_case_id}")
    else:
        print(f"Using the provided case_id: {target_case_id}")

    # Extract data for the chosen case
    trace_df = test_log[test_log[case_id_name] == target_case_id]
    trace_history = trace_df[activity_column_name].tolist()
    query_instance = query_instances_by_case[target_case_id]

    poss = next_possible_activities(trace_history, transition_graph, window_size)
    poss = [a for a in poss if a not in forbidden]

    if not poss:
        print("No possible next activity for this case.")
        return

    act_with_res = candidate_resources_for_case(trace_history, poss, transition_graph, window_size,
                                                act_with_res, resource_counts, min_res_share)
    valid_pairs = _build_valid_pairs(poss, act_with_res)
    if not valid_pairs:
        print("No valid action-resource pair.")
        return

    os.makedirs(save_dir, exist_ok=True)

    _run_and_plot_exhaustive(
        case_study=case_study, target_case_id=target_case_id,
        query_instance=query_instance,
        valid_pairs=valid_pairs, baseline_row=baseline_instances_by_case.get(target_case_id),
        predictive_outcome_model=predictive_outcome_model,
        predictive_time_model=predictive_time_model,
        gamma_cls=gamma_cls, gamma_reg=gamma_reg, k=k, save_dir=save_dir,
    )

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Plot Pareto comparison with execution times.')
    parser.add_argument('--case_studies', type=str, default=DEFAULT_CASE_STUDIES,
                        help=f'Comma-separated datasets, one figure each (default: "{DEFAULT_CASE_STUDIES}")')
    parser.add_argument('--case_id', type=str, default=None,
                        help='Specific case ID (optional, only with a single dataset in --case_studies)')
    parser.add_argument('--keep_old', action='store_true',
                        help="Do not delete the dataset's old figures in "
                             "outputs/6_figures/pareto_front/<case_study>/ before plotting")
    parser.add_argument('--k', type=int, default=5, help='Number of top-k points to highlight (default: 5)')
    parser.add_argument('--gamma_cls', type=float, default=0.5,
                        help="Confidence-as-KPI threshold: minimum "
                             "required P(candidate outcome beats baseline) (default: 0.5)")
    parser.add_argument('--gamma_reg', type=float, default=0.5,
                        help="Confidence-as-KPI threshold: minimum "
                             "required P(candidate time beats baseline) (default: 0.5)")
    parser.add_argument('--rebuild-cache', dest='rebuild_cache', action='store_true',
                        help="Force recomputing the (cached) transition system instead of loading it")
    parser.add_argument('--min_next_share', type=float, default=0.01,
                        help="Same as 3a_recommend.py: rarer next activities of a window are not candidates")
    parser.add_argument('--min_res_share', type=float, default=0.05,
                        help="Same as 3a_recommend.py: rarer resources of a (window -> activity) are not candidates")

    args = parser.parse_args()
    case_studies = [cs.strip() for cs in args.case_studies.split(",") if cs.strip()]
    if args.case_id is not None and len(case_studies) != 1:
        parser.error("--case_id needs a single dataset in --case_studies")

    for case_study in case_studies:
        print(f"\n===== {case_study} =====")
        if not args.keep_old:
            paths.clear_old_figures(paths.figures_dir(FIGURES_KIND, case_study), f"pareto_*_{config.METHOD}.jpg")
        try:
            run_and_plot_comparison(case_study=case_study, target_case_id=args.case_id, k=args.k,
                                    gamma_cls=args.gamma_cls, gamma_reg=args.gamma_reg,
                                    rebuild_cache=args.rebuild_cache,
                                    min_next_share=args.min_next_share, min_res_share=args.min_res_share)
        except Exception as e:  # one dataset failing does not stop the others
            print(f"Error during execution ({case_study}): {e}")

