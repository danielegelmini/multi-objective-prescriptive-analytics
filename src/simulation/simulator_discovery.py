"""The simulator of a case study: its Petri net plus the simulation parameters discovered from the event log.

discover_from_eventlog is the expensive step (resource discovery, feature building/alignment, transition weights,
calendars, execution/waiting/arrival time discovery -- typically 3-5 minutes). It depends only on the log and the
net, so its result is cached as JSON (+ _time_first.joblib) under outputs/4_simulation/<cs>/simulator/:
pipeline/4_simulation/4a_discover_simulator.py writes the cache, 4b_simulate.py only reads it, and
experiments/fully_simulated_bpi12/generate_simulated_training_set.py uses the same functions.
"""
from pathlib import Path
from typing import Optional

import pm4py
from pm4py.objects.log.importer.xes import importer as xes_importer

from common import paths
from preprocessing.pre_processing_functions import MIN_CASE_EVENTS, remove_short_traces
from prosit.simulator import SimulatorParameters

# Petri nets (paths.petri_net):
#   fitness1   -> petri_net_fitness1_<cs>.pnml   (0b_discover_petri_net.py): replays the whole log,
#                 so every recommendation of step 3 can be applied -- default since 2026-10-09
#   bestfscore -> petri_net_bestfscore_<cs>.pnml (experiments/split_miner_discovery/): Split Miner, best F-score
PETRI_NETS = ("fitness1", "bestfscore")

# Depth of the decision trees of the simulation parameters discovered for step 4 (the cache of step 4 carries no
# depth tag in its name: paths.simulator_params(cs, net) with depth 0)
STEP4_MAX_DEPTH_TREE = 3


def petri_net_path(case_study: str, petri_net: str = "fitness1") -> Path:
    if petri_net not in PETRI_NETS:
        raise ValueError(f"petri_net must be one of {PETRI_NETS}, got {petri_net!r}")
    return paths.petri_net(case_study, petri_net)


def read_petri_net(pnml_path: Path):
    if not Path(pnml_path).exists():
        raise FileNotFoundError(
            f"No Petri net found at {pnml_path}. The simulation parameters are discovered on an existing net, which "
            f"is not mined here: generate the .pnml first (pipeline/0_log_preparation/0b_discover_petri_net.py, or "
            f"experiments/split_miner_discovery/discover_split_miner.py for the best-F-score net)."
        )
    print(f"Loading Petri net: {pnml_path}")
    return pm4py.read_pnml(str(pnml_path))


def load_cached_parameters(pnml_path: Path, params_cache_path: Path, require_time_first: bool = True,
                           delete_invalid: bool = False) -> Optional[SimulatorParameters]:
    """The cached simulation parameters of the net, or None when there is no usable cache (missing, invalid, or,
    with require_time_first, written before the time-first models existed)."""
    net, im, fm = read_petri_net(pnml_path)
    params = SimulatorParameters(net, im, fm)
    if not Path(params_cache_path).exists():
        return None
    print(f"Loading cached simulation parameters: {params_cache_path}")
    try:
        params.from_json(str(params_cache_path))
    except ValueError as exc:
        # stale cache (e.g. execution times in working minutes, transition weights keyed by label)
        print(f"WARNING: Cached simulator parameters are invalid: {exc}")
        if delete_invalid:
            Path(params_cache_path).unlink(missing_ok=True)
        return None
    if params.time_first_models is None and require_time_first:
        print("WARNING: the cached parameters have no time-first models.")
        return None
    print("Simulation parameters loaded from cache successfully.\n")
    return params


def discover_parameters(case_study: str, pnml_path: Path, params_cache_path: Path,
                        max_depth_tree: int = STEP4_MAX_DEPTH_TREE) -> SimulatorParameters:
    """Discover the simulation parameters of the net from the whole final log of the case study (training and
    test cases), without the cases removed by the preprocessing, like the Petri net; cache them."""
    net, im, fm = read_petri_net(pnml_path)
    params = SimulatorParameters(net, im, fm)
    log_path = paths.final_log(case_study)
    print(f"Loading event log: {log_path}")
    log = remove_short_traces(xes_importer.apply(str(log_path)))
    print(f"Discovering simulation parameters (max_depth_tree={max_depth_tree}) from the whole event log without "
          f"the cases with fewer than {MIN_CASE_EVENTS} events ({len(log)} cases; this can take a few minutes"
          f"{' -- longer with a deeper tree' if max_depth_tree > 3 else ''})...")
    params.discover_from_eventlog(log, max_depth_tree=max_depth_tree)
    Path(params_cache_path).parent.mkdir(parents=True, exist_ok=True)
    params.to_json(str(params_cache_path))
    print(f"Cached simulation parameters to {params_cache_path}\n")
    return params


def load_or_discover_parameters(case_study: str, pnml_path: Path, params_cache_path: Path,
                                max_depth_tree: int = STEP4_MAX_DEPTH_TREE, force_rediscover: bool = False,
                                require_time_first: bool = True) -> SimulatorParameters:
    """The cached parameters when usable (and not force_rediscover), freshly discovered (and cached) otherwise."""
    params = None
    if not force_rediscover:
        params = load_cached_parameters(pnml_path, params_cache_path, require_time_first, delete_invalid=True)
    if params is None:
        print("Discovering the simulation parameters from the event log...\n")
        params = discover_parameters(case_study, pnml_path, params_cache_path, max_depth_tree)
    return params
