#!/usr/bin/env python3
"""
Step 4a: the simulator of a case study -- its Petri net (step 0b) plus the simulation parameters discovered from the
whole final event log (training and test cases, without the cases with fewer than four events, like the Petri net).

The parameters depend only on the log and the net (not on the recommendations, the number of runs or the cases
simulated), so they are discovered once and cached under outputs/4_simulation/<case_study>/simulator/
(simulator_params_<case_study>_<net>.json + _time_first.joblib); 4b_simulate.py only reads that cache. Each net has
its own cache, so the fitness-1 and the best-F-score parameters never mix.

With a usable cache and no --force_rediscover nothing is rediscovered: the cache is only checked.

Usage (from the repository root):
    python pipeline/4_simulation/4a_discover_simulator.py --case_study BAC --force_rediscover
    python pipeline/4_simulation/4a_discover_simulator.py --case_study BPI12 --petri_net bestfscore
"""
import argparse
import warnings

from common import paths
from simulation.simulator_discovery import PETRI_NETS, STEP4_MAX_DEPTH_TREE, load_or_discover_parameters, petri_net_path

warnings.filterwarnings("ignore")


def parse_args():
    parser = argparse.ArgumentParser(description="Discover (and cache) the simulation parameters of a case study.")
    parser.add_argument("--case_study", type=str, default="BAC", help="Case study (default: BAC).")
    parser.add_argument("--petri_net", choices=PETRI_NETS, default="fitness1",
                        help="Petri net simulated: 'fitness1' (default; replays the whole log so every recommendation "
                             "can be applied) or 'bestfscore' (the Split Miner net with the best F-score used before "
                             "2026-10-09). Each net has its own parameters cache.")
    parser.add_argument("--force_rediscover", action="store_true",
                        help="Ignore any cached simulation parameters and re-run discovery from the event log, "
                             "overwriting the cache.")
    parser.add_argument("--legacy_routing", action="store_true",
                        help="Accept a cache without the time-first models (only needed by 4b_simulate.py "
                             "--legacy_routing); otherwise such a cache is rediscovered.")
    return parser.parse_args()


def main():
    args = parse_args()
    pnml_path = petri_net_path(args.case_study, args.petri_net)
    params_cache_path = paths.simulator_params(args.case_study, pnml_path)
    load_or_discover_parameters(args.case_study, pnml_path, params_cache_path, max_depth_tree=STEP4_MAX_DEPTH_TREE,
                                force_rediscover=args.force_rediscover, require_time_first=not args.legacy_routing)
    print(f"Simulator of {args.case_study} ready: {params_cache_path}")


if __name__ == "__main__":
    main()
