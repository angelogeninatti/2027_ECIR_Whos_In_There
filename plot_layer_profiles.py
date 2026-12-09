#!/usr/bin/env python3
"""
plot_layer_profiles.py  -  The paper's layer-wise figure (RQ1, where the user
signal sits).

One row per experiment (ten models x three datasets, in Table 1 order), one
cell per layer, placed at its relative depth l/L so that networks of 26 to 40
layers share the same horizontal axis. Cell colour is the user-consistency
profile S^(l) of that experiment, min-max normalized within the row: the
darkest cells of a row are its most consistent layers, wherever the row's
absolute level lies. Dashed lines mark the early / middle / late blocks used
in the paper. Daggers mark the experiments with no significant layer in
Table 1 (Ministral-3B on all three datasets, Ministral-8B on MovieLens).

Reads only results/layer_position.csv and results/item_confound_control.csv,
so it runs without the activation files.

Usage:
    python plot_layer_profiles.py [--input-dir results] [--output fig_layer_profiles.pdf]
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from experiments import DATASET_ORDER, MODEL_ORDER  # noqa: E402

# Sequential single-hue ramp (light = least consistent layer of the row).
RAMP = ["#eef5fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced",
        "#2370cd", "#1757ac", "#0e3d7e"]
CMAP = LinearSegmentedColormap.from_list("consistency", RAMP)
INK, INK_DIM = "#191919", "#666666"


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", default="results")
    parser.add_argument("--output", default="fig_layer_profiles.pdf")
    args = parser.parse_args()

    inp = Path(args.input_dir)
    position = {(r["model"], r["dataset"]): r for r in read_csv(inp / "layer_position.csv")}
    sig = {(r["model"], r["dataset"]): float(r["pct_layers_within_gt_same_item_sig"])
           for r in read_csv(inp / "item_confound_control.csv")}

    # Table 1 order: models by size, datasets ML / GR / CL; a small gap between models.
    rows, y, gap = [], 0.0, 0.6
    for model in MODEL_ORDER:
        for dataset in DATASET_ORDER:
            rows.append((model, dataset, y))
            y += 1
        y += gap
    height = y - gap

    plt.rcParams.update({"font.size": 6.5, "font.family": "serif",
                         "axes.linewidth": 0.4, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(4.8, 1.35))

    for model, dataset, y0 in rows:
        r = position[(model, dataset)]
        s = np.array([float(v) for v in r["layer_consistency"].split(";")])
        n = len(s)
        norm = (s - s.min()) / (s.max() - s.min())
        edges = np.arange(n + 1) / n
        ax.pcolormesh(edges, [y0, y0 + 1], norm[None, :], cmap=CMAP,
                      vmin=0, vmax=1, shading="flat", rasterized=True)

    # Mark the experiments with no significant layer (Table 1): one dagger per
    # model, centred on its rows without signal.
    for model in MODEL_ORDER:
        ys = [y0 + 0.5 for m, d, y0 in rows if m == model and sig[(m, d)] == 0]
        if ys:
            ax.text(1.01, np.mean(ys), r"$\dagger$", va="center", ha="left",
                    fontsize=7, color=INK)

    # Model labels, centred on their three rows.
    centers = [rows[3 * i + 1][2] + 0.5 for i in range(len(MODEL_ORDER))]
    ax.set_yticks(centers, MODEL_ORDER)
    ax.tick_params(axis="y", length=0, pad=2)
    ax.set_ylim(height, 0)
    ax.set_xlim(0, 1)

    # Block boundaries (nominal thirds; the exact cut is floor(L/3), floor(2L/3)).
    for b in (1 / 3, 2 / 3):
        ax.axvline(b, color="white", lw=1.6)
        ax.axvline(b, color=INK, lw=0.45, ls=(0, (2, 1.5)))
    for x, name in ((1 / 6, "early"), (0.5, "middle"), (5 / 6, "late")):
        ax.text(x, -0.6, name, ha="center", va="bottom", fontsize=6.5, color=INK)

    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("relative layer depth  $\\ell/L$", labelpad=1.5)
    ax.tick_params(axis="x", length=2, pad=1.5)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)

    cax = fig.add_axes([0.91, 0.2, 0.012, 0.62])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=CMAP), cax=cax, ticks=[0, 1])
    cb.ax.set_yticklabels(["row min", "row max"], fontsize=5.5)
    cb.outline.set_linewidth(0.3)
    cb.ax.tick_params(length=1.5, pad=1)

    fig.subplots_adjust(left=0.155, right=0.875, top=0.88, bottom=0.21)
    fig.savefig(args.output, dpi=600)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
