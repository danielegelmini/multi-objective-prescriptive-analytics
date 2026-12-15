"""Helpers shared by the two Petri-net discoveries: the fitness-1 net of the pipeline
(pipeline/0_log_preparation/0b_discover_petri_net.py) and the best-F-score Split Miner net
(experiments/split_miner_discovery/discover_split_miner.py). Neither script imports the other.

Importing this module silences every tqdm progress bar (pm4py's replay and alignments print one per call).
"""
import io
import os
import re
import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import pm4py
import tqdm
from pm4py.visualization.petri_net import visualizer as pn_visualizer

_original_tqdm_init = tqdm.tqdm.__init__


def _silent_tqdm_init(self, *args, **kwargs):
    kwargs["disable"] = True
    _original_tqdm_init(self, *args, **kwargs)


tqdm.tqdm.__init__ = _silent_tqdm_init


# ---------------------------------------------------------------------------
# Event log loading
# ---------------------------------------------------------------------------
def load_event_log(xes_path: str):
    """Read a PM4Py-compatible XES log and convert it into a PM4Py EventLog object."""
    return pm4py.read_xes(str(xes_path))


# ---------------------------------------------------------------------------
# Petri net rendering helper
# ---------------------------------------------------------------------------
def ensure_graphviz_on_path():
    """Graphviz's `dot` ships with the conda environment (Library/bin on Windows) but is not always on PATH;
    the `dot.BAT` wrapper in Scripts/ that shutil.which may find cannot be run by the graphviz package."""
    candidate = Path(sys.prefix) / "Library" / "bin"
    if (candidate / "dot.exe").exists():
        os.environ["PATH"] = str(candidate) + os.pathsep + os.environ.get("PATH", "")
    elif shutil.which("dot") is None:
        print("  [!] Graphviz 'dot' not found: the .jpg images will not be saved (the .pnml nets are)")


def _clean_graphviz_body(gviz):
    """Clean up the graphviz labels/attributes of visible (non-silent) transitions."""
    new_body = []
    for line in gviz.body:
        is_silent = (
            "fillcolor=black" in line
            or 'fillcolor="#000000"' in line
            or 'label=""' in line
        )
        is_box = "shape=box" in line or 'shape="box"' in line

        if is_box and not is_silent:
            match_label = re.search(r'label="(.*?)"', line)
            if match_label:
                raw_text = match_label.group(1)
                clean_text = (
                    raw_text.replace("\\n", " ").replace("\\l", " ").replace("\\r", " ").strip()
                )
                line = re.sub(r'label=".*?"', f'label="{clean_text}"', line)

            line = re.sub(r'width\s*=\s*"?[\d\.]+"?', "", line)
            line = re.sub(r'height\s*=\s*"?[\d\.]+"?', "", line)
            line = re.sub(r'fixedsize\s*=\s*"?\w+"?', "", line)

            line = re.sub(r",\s*,", ",", line)
            line = line.replace("[,", "[").replace(",]", "]")

            override_attrs = (
                'shape=box, fixedsize=false, fontname="Helvetica", fontsize=13, '
                'margin="0.15,0.08"'
            )
            line = line.replace("shape=box", override_attrs).replace('shape="box"', override_attrs)

        new_body.append(line)

    gviz.body = new_body
    return gviz


def save_petri_net_image(net, initial_marking, final_marking, jpg_path):
    """Render a Petri net to a JPG image at the given path."""
    gviz = pn_visualizer.apply(net, initial_marking, final_marking)
    gviz = _clean_graphviz_body(gviz)

    png_bytes = gviz.pipe(format="png", quiet=True)

    fig, ax = plt.subplots(figsize=(24, 8))
    img = plt.imread(io.BytesIO(png_bytes))
    ax.imshow(img)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(str(jpg_path), format="jpg", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Quality summary
# ---------------------------------------------------------------------------
def save_quality_row(csv_path: Path, row: dict):
    """Write one net's quality metrics into a summary CSV (one row per case study).

    The row replaces any previous row for the same dataset and the same kind of net (column "net": "fitness1" in
    outputs/0_log_preparation/petri_net_quality.csv, "bestfscore" in outputs/experiments/split_miner_discovery/;
    a rediscovered net overwrites its .pnml too), while the other rows are kept, so the file always describes the
    nets currently saved.
    """
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    new_row = pd.DataFrame([row])
    if csv_path.exists():
        table = pd.read_csv(csv_path)
        if "net" not in table.columns:
            table["net"] = "bestfscore"
        table = table[~((table["dataset"] == row["dataset"]) & (table["net"] == row["net"]))]
        new_row = pd.concat([table, new_row], ignore_index=True)
    new_row.sort_values(["dataset", "net"]).to_csv(csv_path, index=False)
    print(f"  [✓] Quality metrics saved to: {csv_path}")
