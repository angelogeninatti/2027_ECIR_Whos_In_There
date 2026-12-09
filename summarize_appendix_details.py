#!/usr/bin/env python3
"""
summarize_appendix_details.py  -  The numbers of online-appendix sections
A.7-A.10, computed from the CSVs in results/ (no activation files needed).

  A.7  Layer-wise profiles -- which block (early / middle / late) holds the
       majority of the ten top-ranked layers, when layers are ranked by user
       consistency S^(l) (all experiments, and only those with a user signal),
       by the per-layer CLES and by the per-layer Delta^(l); plus the mean CLES
       and Delta of each block.
  A.8  Shared input -- the counts showing that the larger input shared by
       same-user prompts does not produce the signal by itself.
  A.9  Number-of-test-items control -- discarded answers per experiment, how
       the control R^2 relates to them, and how it compares with the
       average-rating R^2.
  A.10 Probe details -- the probed layer of each model and its rank by S^(l).

Usage:
    python summarize_appendix_details.py [--input-dir results]
"""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

from experiments import DATASET_ORDER, MODEL_ORDER

TOP_K = 10
SIG_LEVEL = 0.01
TEST_PREDICTIONS = 10_000  # 1,000 users x 10 held-out items per domain
SHORT = {"MovieLens": "ML", "Goodreads": "GR", "Clothing": "CL"}


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def by_experiment(rows):
    return {(r["model"], r["dataset"]): r for r in rows}


def block_of(layer, n_layers):
    if layer < n_layers // 3:
        return "early"
    return "middle" if layer < 2 * n_layers // 3 else "late"


def majority_block(values):
    """Block holding most of the TOP_K highest values ('tie' if none does)."""
    n = len(values)
    top = np.argsort(-np.asarray(values))[:TOP_K]
    counts = Counter(block_of(int(l), n) for l in top)
    best = max(counts.values())
    winners = [b for b in ("early", "middle", "late") if counts.get(b, 0) == best]
    return winners[0] if len(winners) == 1 else "tie"


def print_counts(label, blocks):
    c = Counter(blocks)
    print(f"  {label:<42}" + "".join(f"{c.get(b, 0):>8}" for b in ("early", "middle", "late", "tie")))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", default="results")
    inp = Path(parser.parse_args().input_dir)

    position = by_experiment(read_csv(inp / "layer_position.csv"))
    confound = by_experiment(read_csv(inp / "item_confound_control.csv"))
    decoding = by_experiment(read_csv(inp / "preference_vector_decoding.csv"))
    accuracy = by_experiment(read_csv(inp / "rating_accuracy.csv"))
    per_layer = defaultdict(list)
    for r in read_csv(inp / "robustness_per_layer.csv"):
        if r["variant"] == "raw_all":
            per_layer[(r["model"], r["dataset"])].append(r)

    keys = [(m, d) for m in MODEL_ORDER for d in DATASET_ORDER]
    profile = {k: np.array([float(v) for v in position[k]["layer_consistency"].split(";")])
               for k in keys}
    sig = {k: float(confound[k]["pct_layers_within_gt_same_item_sig"]) for k in keys}
    layers = {k: sorted(per_layer[k], key=lambda r: int(r["layer"])) for k in keys}
    cles = {k: np.array([float(r["cles"]) for r in layers[k]]) for k in keys}
    delta = {k: np.array([float(r["delta"]) for r in layers[k]]) for k in keys}

    # ------------------------------------------------------------------ A.7
    print("=" * 78)
    print("A.7  Block holding the majority of the ten top-ranked layers")
    print("=" * 78)
    print(f"  {'ten layers ranked by':<42}" + "".join(f"{b:>8}" for b in ("early", "middle", "late", "tie")))
    print_counts("S^(l), all 30 experiments", [majority_block(profile[k]) for k in keys])
    print_counts("S^(l), experiments with a user signal",
                 [majority_block(profile[k]) for k in keys if sig[k] > 0])
    print_counts("CLES (raw activations)", [majority_block(cles[k]) for k in keys])
    print_counts("Delta^(l) (raw activations)", [majority_block(delta[k]) for k in keys])

    print("\n  Mean CLES and Delta over all layers of each block, pooled over experiments:")
    for b in ("early", "middle", "late"):
        c = [v for k in keys for l, v in enumerate(cles[k]) if block_of(l, len(cles[k])) == b]
        d = [v for k in keys for l, v in enumerate(delta[k]) if block_of(l, len(delta[k])) == b]
        print(f"    {b:<8} CLES {np.mean(c):.3f}   Delta {1e3 * np.mean(d):+.1f}e-3")

    # ------------------------------------------------------------------ A.8
    print("\n" + "=" * 78)
    print("A.8  Shared input: where same-user pairs are NOT more similar")
    print("=" * 78)
    table_delta = {k: float(confound[k]["within_user_mean"]) - float(confound[k]["between_user_same_item_mean"])
                   for k in keys}
    print(f"  experiments with no significant layer : {sum(sig[k] == 0 for k in keys)}/30")
    print(f"  experiments with Delta < 0 (Table 1)   : {sum(table_delta[k] < 0 for k in keys)}/30")
    print(f"  experiments with mean CLES <= 0.5      : {sum(cles[k].mean() <= 0.5 for k in keys)}/30")

    # ------------------------------------------------------------------ A.9
    print("\n" + "=" * 78)
    print("A.9  Number-of-test-items control")
    print("=" * 78)

    def r2(k, col):
        v = decoding[k][col]
        return float(v) if v not in ("", "nan") else float("nan")

    discarded = {k: 100 * (1 - int(accuracy[k]["n_predictions"]) / TEST_PREDICTIONS) for k in keys}
    r2_avg = {k: r2(k, "mean_true_rating_r2") for k in keys}
    r2_n = {k: r2(k, "n_items_r2") for k in keys}
    print(f"  {'model':<15}{'dataset':<11}{'disc.%':>8}{'R2_avg':>9}{'R2_n':>9}")
    for k in keys:
        print(f"  {k[0]:<15}{k[1]:<11}{discarded[k]:>8.1f}{r2_avg[k]:>9.3f}{r2_n[k]:>9.3f}")

    defined = [k for k in keys if not np.isnan(r2_n[k])]
    print(f"\n  mean discarded share: " + ", ".join(
        f"{d} {np.mean([discarded[k] for k in keys if k[1] == d]):.1f}%" for d in DATASET_ORDER))
    rho, _ = stats.spearmanr([discarded[k] for k in defined], [r2_n[k] for k in defined])
    print(f"  Spearman rho(discarded share, R2_n)  : {rho:+.2f}")
    print(f"  R2_n > 0                             : {sum(r2_n[k] > 0 for k in defined)}/{len(defined)} "
          f"(mean {np.mean([r2_n[k] for k in defined]):.3f})")
    above = [k for k in keys if np.isnan(r2_n[k]) or r2_avg[k] > r2_n[k]]
    print(f"  R2_avg > R2_n                        : {len(above)}/30; exceptions: "
          + ", ".join(f"{m}/{d}" for m, d in keys if (m, d) not in above))
    rho, _ = stats.spearmanr([r2_avg[k] for k in defined], [r2_n[k] for k in defined])
    print(f"  Spearman rho(R2_avg, R2_n)           : {rho:+.2f}")
    ml = [k for k in keys if k[1] == "MovieLens"]
    print(f"  MovieLens: R2_avg > 0 for {sum(r2_avg[k] > 0 for k in ml)}/10 models")

    # ------------------------------------------------------------------ A.10
    print("\n" + "=" * 78)
    print("A.10 Probed layer and its rank by S^(l) (1 = most consistent)")
    print("=" * 78)
    print(f"  {'model':<15}{'L':>4}{'layer':>7}" + "".join(f"{SHORT[d]:>6}" for d in DATASET_ORDER))
    in_top = 0
    for m in MODEL_ORDER:
        ranks = []
        for d in DATASET_ORDER:
            s = profile[(m, d)]
            layer = int(decoding[(m, d)]["layer"].split("_")[1])
            rank = int((s > s[layer]).sum()) + 1
            in_top += rank <= TOP_K
            ranks.append(rank)
        print(f"  {m:<15}{len(s):>4}{layer:>7}" + "".join(f"{r:>6}" for r in ranks))
    print(f"\n  probed layer among the ten most consistent: {in_top}/30")


if __name__ == "__main__":
    main()
