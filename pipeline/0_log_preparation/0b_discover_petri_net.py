#!/usr/bin/env python3
"""
0b_discover_petri_net.py
========================

For every case study, builds a Petri net that replays its WHOLE event log with fitness 1, and is
the net the simulations of step 4 use (since 2026-10-09).

The net is the directly-follows graph (DFG) of the full log without W_ activities
`outputs/0_log_preparation/<dataset>/log_<dataset>_no_start_W_filtered.xes` (written by 0a_filter_W_activities.py;
it is the net the start-time estimation 0c_estimate_start_times.py uses to build the final log_<dataset>.xes; only
the order of the completions matters, so its fake start times are irrelevant; BAC, with real start times, uses its
original log), without the cases with fewer than four events (removed by the preprocessing as well; only BAC has
them, 2026-11-09), converted with pm4py's "activity defines place" variant: one place per activity ("the last
activity executed was X"), one visible transition per observed step X -> Y, plus the start and end activities.
So:
  - every trace of the log is replayable (fitness 1), whatever its loops or rare steps;
  - unlike a flower model it only allows the steps X -> Y actually observed, so it keeps a reasonable
    precision (it forgets only the long-range constraints, i.e. what happened before the last activity);
  - every recommendation of step 3 can be applied in the simulation: the recommender proposes, after a
    prefix ending with X, only next activities Y observed after a window ending with X in the training
    log, hence steps X -> Y that are in the DFG of the full log.

For every case study it saves, in `outputs/0_log_preparation/<dataset>/`:
    - petri_net_fitness1_<dataset>.pnml   -> the Petri net (PNML format)
    - petri_net_fitness1_<dataset>.jpg    -> a rendered image of it (needs Graphviz)
and records its quality as one row (net = "fitness1") of `outputs/0_log_preparation/petri_net_quality.csv`.

Fitness and precision are computed with TOKEN-BASED replay: alignment-based precision runs out of memory
on these loop-rich nets (> 10 GB on BPI12). The best-F-score Split Miner nets
(experiments/split_miner_discovery/) were measured with alignments, so the two are not exactly comparable
(column `metric`).

Usage (from the repository root)
-----
    python pipeline/0_log_preparation/0b_discover_petri_net.py
    python pipeline/0_log_preparation/0b_discover_petri_net.py --case_studies "BAC,BPI12"
"""

import argparse
import os
import time
import warnings
from datetime import datetime

import pm4py
from pm4py.objects.conversion.dfg import converter as dfg_converter

from common import config, paths
from log_preparation.discovery import ensure_graphviz_on_path, load_event_log, save_petri_net_image, save_quality_row
from preprocessing.pre_processing_functions import remove_short_cases

DEFAULT_CASE_STUDIES = ",".join(config.DEFAULT_CASE_STUDIES)


def build_fitness1_net(log):
    """DFG of the log -> Petri net, 'activity defines place' variant. Returns (net, im, fm, n_dfg_edges)."""
    dfg, start_activities, end_activities = pm4py.discover_dfg(log)
    variant = dfg_converter.Variants.VERSION_TO_PETRI_NET_ACTIVITY_DEFINES_PLACE
    params = variant.value.Parameters
    net, im, fm = dfg_converter.apply(dfg, variant=variant, parameters={
        params.START_ACTIVITIES: start_activities, params.END_ACTIVITIES: end_activities})
    return net, im, fm, len(dfg)


def process_case_study(case_study: str):
    # the log without W_ activities; a case study without one (BAC, real start times; BPI12_sim, simulated from a
    # net discovered without W_ activities) uses its final log
    xes_path = paths.discovery_log(case_study)
    if not xes_path.exists():
        print(f"[!] {case_study}: no log at {xes_path}, skipped")
        return
    if xes_path != paths.w_filtered_log(case_study):
        print(f"[i] {case_study}: no {paths.w_filtered_log(case_study).name}, using {xes_path.name}")
    t0 = time.time()
    print(f"=== {case_study} ({xes_path}) ===")
    # without the cases removed by the preprocessing (fewer than MIN_CASE_EVENTS events; only BAC has them)
    log = remove_short_cases(load_event_log(str(xes_path)))
    net, im, fm, n_edges = build_fitness1_net(log)

    pnml_path = paths.petri_net(case_study, "fitness1")
    jpg_path = pnml_path.with_suffix(".jpg")
    paths.ensure_dir(pnml_path.parent)
    pm4py.write_pnml(net, im, fm, str(pnml_path))
    print(f"  [ok] Saved: {pnml_path}")
    try:
        save_petri_net_image(net, im, fm, jpg_path)
        print(f"  [ok] Saved: {jpg_path}")
    except Exception as exc:  # the image is only for reading; the .pnml is what the simulator uses
        print(f"  [!] Image not saved ({type(exc).__name__}: {exc})")

    fit = pm4py.fitness_token_based_replay(log, net, im, fm)
    precision = pm4py.precision_token_based_replay(log, net, im, fm)
    fitness = fit["log_fitness"]
    f_score = 2 * fitness * precision / (fitness + precision) if fitness + precision > 0 else 0.0
    print(f"  [ok] token-based fitness {fitness:.4f} (fitting traces {fit['perc_fit_traces']:.1f}%) | "
          f"precision {precision:.4f} | F-score {f_score:.4f} | {(time.time() - t0) / 60:.1f} min")
    if fitness < 1 - 1e-9:
        print("  [!] WARNING: fitness below 1 -- some recommendations may not be applicable in the simulation")

    n_silent = sum(t.label is None for t in net.transitions)
    save_quality_row(paths.petri_net_quality_csv("fitness1"), {
        "dataset": case_study,
        "net": "fitness1",
        "miner": "dfg_activity_defines_place",
        "metric": "token_based",
        "epsilon": float("nan"),
        "eta": float("nan"),
        "fitness": fitness,
        "fitting_traces_pct": fit["perc_fit_traces"],
        "precision": precision,
        "f_score": f_score,
        "n_places": len(net.places),
        "n_visible_transitions": len(net.transitions) - n_silent,
        "n_silent_transitions": n_silent,
        "n_dfg_edges": n_edges,
        "n_traces": log["case:concept:name"].nunique() if hasattr(log, "columns") else len(log),
        "pnml": str(pnml_path.relative_to(paths.ROOT)) if paths.ROOT in pnml_path.parents else str(pnml_path),
        "discovered_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    })
    print()


def main():
    parser = argparse.ArgumentParser(description="Build, for every case study, a fitness-1 Petri net "
                                                 "(directly-follows graph, 'activity defines place') from its full log.")
    parser.add_argument("--case_studies", default=DEFAULT_CASE_STUDIES,
                        help=f"Comma-separated case studies (default: {DEFAULT_CASE_STUDIES}).")
    args = parser.parse_args()

    warnings.filterwarnings("ignore")
    os.environ.pop("GV_FILE_PATH", None)
    ensure_graphviz_on_path()
    for cs in [c.strip() for c in args.case_studies.split(",") if c.strip()]:
        process_case_study(cs)
    print("Done.")


if __name__ == "__main__":
    main()
