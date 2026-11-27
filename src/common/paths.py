"""Every path of the project, in one place: scripts never build a path by hand.

Layout (repository root = the folder that holds src/):

    data/raw/<cs>/                                original event logs, read only
    outputs/0_log_preparation/<cs>/                 log without W_ activities, fitness-1 Petri net, start-time
                                                    estimation, final log with the estimated start times
    outputs/1_preprocessing/<cs>/                   preprocessed_data, train/test sets
    outputs/2_predictive_models/<cs>/               CatBoost models and their hyperparameters
    outputs/3_recommendations/<cs>/                 recommendation files (+ cache/ of the transition system)
    outputs/4_simulation/<cs>/                      simulator/ (parameters), baseline/, <method>/<rank>/
    outputs/5_evaluation/<cs>/                      evaluation tables
    outputs/6_figures/                              figures of the Pareto fronts
    outputs/experiments/<name>/                     outputs of the scripts in experiments/

Every function returns a Path and creates nothing; the scripts create the folders they write to (ensure_dir).

THESIS_OUTPUTS (environment variable) moves the whole outputs/ folder, e.g. for a smoke test in a temporary folder.
"""
import os
from pathlib import Path

from common.config import METHOD

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
OUTPUTS = Path(os.environ.get("THESIS_OUTPUTS", ROOT / "outputs"))

LOG_PREPARATION = OUTPUTS / "0_log_preparation"
PREPROCESSING = OUTPUTS / "1_preprocessing"
PREDICTIVE_MODELS = OUTPUTS / "2_predictive_models"
RECOMMENDATIONS = OUTPUTS / "3_recommendations"
SIMULATION = OUTPUTS / "4_simulation"
EVALUATION = OUTPUTS / "5_evaluation"
FIGURES = OUTPUTS / "6_figures"
EXPERIMENTS = OUTPUTS / "experiments"


def ensure_dir(path) -> Path:
    """Create the folder `path` (and its parents) if missing; returns it as a Path."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


# ---------------------------------------------------------------------------------------------------------------------
# Step 0: event logs and Petri nets
# ---------------------------------------------------------------------------------------------------------------------
def raw_dir(cs) -> Path:
    return DATA_RAW / cs


def raw_log(cs) -> Path:
    """The original log: log_<cs>_no_start.xes (fake start times), or log_<cs>.xes when it already has real start
    times (BAC)."""
    no_start = raw_dir(cs) / f"log_{cs}_no_start.xes"
    return no_start if no_start.exists() else raw_dir(cs) / f"log_{cs}.xes"


def log_preparation_dir(cs) -> Path:
    return LOG_PREPARATION / cs


def w_filtered_log(cs) -> Path:
    """The original log without the W_ activities (0a_filter_W_activities.py)."""
    return log_preparation_dir(cs) / f"log_{cs}_no_start_W_filtered.xes"


def final_log(cs) -> Path:
    """The log the pipeline works on: with the estimated start times (0c_estimate_start_times.py), or the original
    log when it has real start times (BAC)."""
    real_start = raw_dir(cs) / f"log_{cs}.xes"
    return real_start if real_start.exists() else log_preparation_dir(cs) / f"log_{cs}.xes"


def discovery_log(cs) -> Path:
    """The log the fitness-1 Petri net is discovered from: the log without W_ activities when there is one."""
    w = w_filtered_log(cs)
    return w if w.exists() else final_log(cs)


def start_time_estimation_dir(cs) -> Path:
    return log_preparation_dir(cs) / "start_time_estimation"


def split_miner_dir(cs=None) -> Path:
    base = experiment_dir("split_miner_discovery")
    return base if cs is None else base / cs


def petri_net(cs, kind="fitness1") -> Path:
    """The Petri net of a case study: "fitness1" (the net of the pipeline, 0b_discover_petri_net.py) or
    "bestfscore" (Split Miner, experiments/split_miner_discovery/)."""
    if kind == "fitness1":
        return log_preparation_dir(cs) / f"petri_net_fitness1_{cs}.pnml"
    if kind == "bestfscore":
        return split_miner_dir(cs) / f"petri_net_bestfscore_{cs}.pnml"
    raise ValueError(f"Unknown Petri net kind {kind!r} (fitness1 | bestfscore)")


def petri_net_quality_csv(kind="fitness1") -> Path:
    return (LOG_PREPARATION if kind == "fitness1" else split_miner_dir()) / "petri_net_quality.csv"


# ---------------------------------------------------------------------------------------------------------------------
# Steps 1-3
# ---------------------------------------------------------------------------------------------------------------------
def preprocessing_dir(cs) -> Path:
    """train_data.csv, test_data.csv, test_log.csv, test_log_with_last_act.csv, preprocessed_data.csv."""
    return PREPROCESSING / cs


def model_dir(cs) -> Path:
    return PREDICTIVE_MODELS / cs


def recommendations_dir(cs) -> Path:
    return RECOMMENDATIONS / cs


def recommendation_file(cs, rank, k) -> Path:
    return recommendations_dir(cs) / f"recommendations_{cs}_{METHOD}_top{rank}of{k}.csv"


def transition_cache(cs, window_size) -> Path:
    return recommendations_dir(cs) / "cache" / f"transition_ws{window_size}.joblib"


# ---------------------------------------------------------------------------------------------------------------------
# Step 4: simulator and simulations
# ---------------------------------------------------------------------------------------------------------------------
def simulation_dir(cs) -> Path:
    return SIMULATION / cs


def simulator_dir(cs) -> Path:
    """The simulation parameters discovered from the log (4a_discover_simulator.py)."""
    return simulation_dir(cs) / "simulator"


def simulator_params(cs, net_path, depth=0) -> Path:
    """The cached simulation parameters of `cs` for the Petri net `net_path` (JSON; the time-first models are
    saved next to it, same name + _time_first.joblib)."""
    depth_tag = f"_depth{depth}" if depth and depth > 0 else ""
    folder = simulator_dir(cs) if Path(net_path).stem.startswith("petri_net_fitness1") else split_miner_dir(cs) / "simulator"
    return folder / f"simulator_params_{cs}_{Path(net_path).stem}{depth_tag}.json"


def simulation_runs_dir(cs, rank=None) -> Path:
    """The simulated logs sim_<i>.csv: baseline/ (rank None, no recommendation) or <method>/<rank>/."""
    return simulation_dir(cs) / ("baseline" if rank is None else f"{METHOD}/{rank}")


def simulation_summary(cs) -> Path:
    return simulation_dir(cs) / "simulation_summary.txt"


# ---------------------------------------------------------------------------------------------------------------------
# Steps 5-6
# ---------------------------------------------------------------------------------------------------------------------
def evaluation_dir(cs) -> Path:
    return EVALUATION / cs


def figures_dir(kind, cs=None) -> Path:
    """kind: "pareto_front" (6a), "predicted_vs_simulated" (6b), "front_size_examples"."""
    base = FIGURES / kind
    return base if cs is None else base / cs


def experiment_dir(name) -> Path:
    return EXPERIMENTS / name


def clear_old_figures(folder: Path, pattern: str) -> int:
    """Delete the files of `folder` matching the glob `pattern` (not recursive); returns how many were deleted.

    Each figure script deletes, before writing, the figures it would itself produce (its own filename pattern, only
    for the case study it is run on), so its folder always holds the output of the last run and nothing else.
    """
    folder = Path(folder)
    if not folder.exists():
        return 0
    old = [f for f in folder.glob(pattern) if f.is_file()]
    for f in old:
        f.unlink()
    if old:
        print(f"Deleted {len(old)} old figure(s) {pattern} in {folder}")
    return len(old)
