"""
Turn the per-(model, dataset) CSVs in results/ into the numbers reported in the
paper: Table 1 in full (per model and per dataset) and every aggregate claim
made in the RQ1 and RQ2 sections.

This exists so those numbers are reproducible from a script rather than
eyeballed from the CSVs. The CSVs themselves are written by
analyze_user_modeling.py (item confound control, preference-vector decoding),
run_layer_position.py (layer position) and run_layer_concentration.py (how few
layers carry the signal).

Usage:
    python summarize_user_modeling_results.py --input-dir results
"""

import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).parent / "src"))

from experiments import DATASETS, MODEL_ORDER  # noqa: E402

# Table 1's dataset columns: the labels the CSVs use, and their headers.
DATASET_ORDER = [name for name, _ in DATASETS]
DATASET_HEADERS = [header for _, header in DATASETS]


def read_csv(path: Path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def f(row, key):
    return float(row[key])


def by_model_dataset(rows, value):
    """{model: {dataset: value(row)}} for a one-row-per-(model, dataset) CSV."""
    table = defaultdict(dict)
    for row in rows:
        table[row["model"]][row["dataset"]] = value(row)
    return table


def dec(x, places=3):
    """Format like the paper: .261, -.002 (leading zero dropped)."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "  n/a"
    text = f"{x:.{places}f}"
    return text.replace("0.", ".", 1) if text.startswith(("0.", "-0.")) else text


def integer(x):
    """
    Round like the paper does, half away from zero, so that a Sig. of exactly
    2.5% prints as 3 here and in Table 1. Python's own formatting rounds halves
    to even and would print 2.
    """
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    magnitude = math.floor(abs(x) + 0.5)
    # Keep the sign even when the magnitude rounds to zero, so a small negative
    # Delta shows as -0, the way Table 1 prints it.
    return f"-{magnitude:.0f}" if x < 0 else f"{magnitude:.0f}"


def print_table(table, formatter, width=6):
    """One block of Table 1: a value per model per dataset, plus a mean column."""
    header = "".join(f"{h:>{width}}" for h in DATASET_HEADERS + ["Avg"])
    print(f"  {'Model':<16}{header}")
    for label in MODEL_ORDER:
        values = [table[label].get(c) for c in DATASET_ORDER]
        present = [v for v in values if v is not None and not math.isnan(v)]
        cells = values + [mean(present) if present else float("nan")]
        print(f"  {label:<16}" + "".join(f"{formatter(v):>{width}}" for v in cells))
    print(f"  {'-' * (16 + width * 4)}")
    row_means = []
    for c in DATASET_ORDER + [None]:
        if c is None:
            pooled = [v for label in MODEL_ORDER for v in table[label].values()
                      if v is not None and not math.isnan(v)]
        else:
            pooled = [table[label][c] for label in MODEL_ORDER if c in table[label]
                      and not math.isnan(table[label][c])]
        row_means.append(mean(pooled) if pooled else float("nan"))
    print(f"  {'Avg.':<16}" + "".join(f"{formatter(v):>{width}}" for v in row_means))


# --------------------------------------------------------------------------
# RQ1: is a user signal present?
# --------------------------------------------------------------------------

def summarize_signal_presence(confound_rows):
    print("=" * 78)
    print("RQ1: A user signal is detectable  (Table 1: Delta, Sig.)")
    print("=" * 78)

    def delta(row):
        return f(row, "within_user_mean") - f(row, "between_user_same_item_mean")

    def sig(row):
        return f(row, "pct_layers_within_gt_same_item_sig")

    print("\nDelta, in units of 10^-3: mean similarity of same-user pairs minus mean")
    print("similarity of item-controlled pairs (different users rating the same item).\n")
    print_table(by_model_dataset(confound_rows, lambda r: 1000 * delta(r)), integer)

    print("\nSig.: % of layers at which the same-user pairs are significantly more")
    print("similar (one-sided Mann-Whitney U, Bonferroni-Holm corrected, p<0.01).\n")
    print_table(by_model_dataset(confound_rows, sig), integer)

    all_sig = [sig(r) for r in confound_rows]
    n = len(confound_rows)
    majority = [s for s in all_sig if s >= 50.0]
    partial = [s for s in all_sig if 0.0 < s < 50.0]
    none = [r for r in confound_rows if sig(r) == 0.0]

    print(f"\nAcross all {n} experiments (model x dataset):")
    print(f"  >= half of layers significant  : {len(majority)}/{n} "
          f"(mean {mean(majority):.0f}% of layers each)")
    print(f"  Some but < half significant    : {len(partial)}/{n} "
          f"(mean {mean(partial):.0f}% of layers each)")
    print(f"  No significant layer            : {len(none)}/{n} "
          f"({', '.join(r['model'] + '/' + r['dataset'] for r in none)})")
    print(f"  Signal detectable (>= 1 layer)  : {n - len(none)}/{n}")
    print(f"  Mean % of layers significant    : {mean(all_sig):.0f}%")
    print(f"  Mean Delta                      : {1000 * mean(delta(r) for r in confound_rows):+.0f} x 10^-3")

    per_model = by_model_dataset(confound_rows, sig)
    with_signal = [label for label in MODEL_ORDER
                   if max(per_model[label].values(), default=0.0) > 0.0]
    with_majority = [label for label in MODEL_ORDER
                     if max(per_model[label].values(), default=0.0) >= 50.0]
    print(f"  Models with a signal on >= 1 dataset  : {len(with_signal)}/10")
    print(f"  Models reaching half on >= 1 dataset  : {len(with_majority)}/10"
          f"  (not: {', '.join(m for m in MODEL_ORDER if m not in with_majority)})")

    print("\nPer dataset:")
    for dataset in DATASET_ORDER:
        rows = [r for r in confound_rows if r["dataset"] == dataset]
        sigs = [sig(r) for r in rows]
        print(f"  {dataset:<12} mean Sig. {mean(sigs):>3.0f}%   "
              f">= half in {sum(1 for s in sigs if s >= 50.0)}/{len(rows)} models   "
              f"mean Delta {1000 * mean(delta(r) for r in rows):+.0f} x 10^-3")


# --------------------------------------------------------------------------
# RQ1: where the signal sits
# --------------------------------------------------------------------------

def summarize_layer_position(layer_rows):
    print("\n" + "=" * 78)
    print("RQ1: The user signal sits in early layers  (layer position)")
    print("=" * 78)
    print("\nEach experiment's ten most consistent layers by S^(l), located across the")
    print("first, middle and last third of that network. The first count is over")
    print("experiments: in how many of them does each third hold the majority of that")
    print("experiment's own top layers (an experiment whose top layers split evenly")
    print("between two thirds is counted as tied instead). The second pools the top")
    print("layers themselves over all experiments.\n")

    def report(label, rows):
        first = sum(int(r["top_k_in_first_third"]) for r in rows)
        middle = sum(int(r["top_k_in_middle_third"]) for r in rows)
        last = sum(int(r["top_k_in_last_third"]) for r in rows)
        total = first + middle + last

        brackets = [0, 0, 0]
        ties = 0
        for r in rows:
            counts = [int(r["top_k_in_first_third"]), int(r["top_k_in_middle_third"]),
                      int(r["top_k_in_last_third"])]
            leaders = [i for i, c in enumerate(counts) if c == max(counts)]
            if len(leaders) > 1:
                ties += 1
            else:
                brackets[leaders[0]] += 1

        correlations = [f(r, "depth_pearson_r") for r in rows]
        variances = [f(r, "layer_consistency_variance") for r in rows]

        print(f"  {label:<12} n={len(rows):>3}")
        print(f"    experiments whose top layers sit mostly in the first/middle/last "
              f"third: {brackets[0]}/{brackets[1]}/{brackets[2]}"
              f"   ({ties} split evenly between two thirds)")
        print(f"    top layers pooled, per third: "
              f"{100 * first / total:5.1f}% /{100 * middle / total:5.1f}% /{100 * last / total:5.1f}%")
        print(f"    Pearson r vs. depth = {mean(correlations):+.3f}"
              f"   var(S) = {mean(variances):.1e} "
              f"[{min(variances):.1e}, {max(variances):.1e}]")

    report("all", layer_rows)

    by_dataset = defaultdict(list)
    for r in layer_rows:
        by_dataset[r["dataset"]].append(r)
    for dataset in DATASET_ORDER:
        if dataset in by_dataset:
            report(dataset, by_dataset[dataset])

    print("\n  Most consistent layer per experiment:")
    for r in sorted(layer_rows, key=lambda x: (x["model"], x["dataset"])):
        print(f"    {r['model']:<16}{r['dataset']:<12}layer {int(r['top_layer']):>2} "
              f"of {int(r['n_layers'])}")


def summarize_layer_concentration(concentration_rows):
    """
    The paragraph that asks how many layers actually carry the signal, rather
    than which third of the network they fall in: the layer counts needed to
    reach half and 90% of each network's above-background excess E^(l), and the
    share the strongest layers hold. Computed by run_layer_concentration.py.
    """
    print("\n" + "=" * 78)
    print("RQ1: How few layers carry the signal  (layer concentration)")
    print("=" * 78)
    print("\nEach network's background level is its median layer, so layer l's excess")
    print("is E^(l) = max(S^(l) - median_l S^(l), 0). Below: the smallest number of")
    print("layers, taken strongest-first, whose excess reaches a given share of the")
    print("total, and the share held by the strongest layers themselves.\n")

    def report(label, rows):
        def col(key):
            return [f(r, key) for r in rows]

        half, ninety = col("layers_for_50"), col("layers_for_90")
        top1, top3 = col("top1_share"), col("top3_share")

        print(f"  {label:<12} n={len(rows):>3}")
        print(f"    layers for 50% of the signal: mean {mean(half):4.1f}"
              f"   range [{min(half):.0f}, {max(half):.0f}]")
        print(f"    layers for 90% of the signal: mean {mean(ninety):4.1f}"
              f"   range [{min(ninety):.0f}, {max(ninety):.0f}]")
        print(f"    share held by the strongest layer   : {100 * mean(top1):4.1f}%")
        print(f"    share held by the strongest 3 layers: {100 * mean(top3):4.1f}%")

    report("all", concentration_rows)

    by_dataset = defaultdict(list)
    for r in concentration_rows:
        by_dataset[r["dataset"]].append(r)
    for dataset in DATASET_ORDER:
        if dataset in by_dataset:
            report(dataset, by_dataset[dataset])



# --------------------------------------------------------------------------
# RQ2: what the signal encodes
# --------------------------------------------------------------------------

def summarize_decoding(decoding_rows):
    print("\n" + "=" * 78)
    print("RQ2: The user signal carries how a user rates  (Table 1: R^2)")
    print("=" * 78)
    print("\nCross-validated (out-of-sample) R^2 for reading a user's average rating")
    print("and rating variance out of their preference vector.\n")

    print("R^2_avg (average rating):\n")
    print_table(by_model_dataset(decoding_rows, lambda r: f(r, "mean_true_rating_r2")), dec)
    print("\nR^2_var (rating variance):\n")
    print_table(by_model_dataset(decoding_rows, lambda r: f(r, "rating_variance_r2")), dec)

    r2_avg = [f(r, "mean_true_rating_r2") for r in decoding_rows]
    r2_var = [f(r, "rating_variance_r2") for r in decoding_rows]
    control = [f(r, "n_items_r2") for r in decoding_rows]
    control_defined = [x for x in control if not math.isnan(x)]
    n = len(decoding_rows)

    print(f"\nAcross all {n} experiments:")
    print(f"  Average rating : mean R^2 {mean(r2_avg):.3f}, up to {max(r2_avg):.2f}, "
          f"positive in {sum(1 for x in r2_avg if x > 0)}/{n}")
    print(f"  Rating variance: mean R^2 {mean(r2_var):.3f}, "
          f"positive in {sum(1 for x in r2_var if x > 0)}/{n}")
    print(f"  Control target (number of test items, encoded by neither the prompt nor")
    print(f"  the ratings): mean R^2 {mean(control_defined):.3f}, positive in "
          f"{sum(1 for x in control_defined if x > 0)}/{len(control_defined)} "
          f"experiments where it is defined")

    layers = sorted({(r["model"], r["layer"]) for r in decoding_rows})
    print("\n  Probed layer per model (chosen as an early layer, Sect. RQ1):")
    print("    " + ", ".join(f"{m} {layer.replace('layer_', '')}" for m, layer in layers))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", default="results")
    args = parser.parse_args()
    input_dir = Path(args.input_dir)

    summarize_signal_presence(read_csv(input_dir / "item_confound_control.csv"))

    layer_position_path = input_dir / "layer_position.csv"
    if layer_position_path.exists():
        summarize_layer_position(read_csv(layer_position_path))
    else:
        print(f"\n[note] {layer_position_path} not found - "
              f"run run_layer_position.py for the RQ1 layer-position numbers.")

    concentration_path = input_dir / "layer_concentration_consistency.csv"
    if concentration_path.exists():
        summarize_layer_concentration(read_csv(concentration_path))
    else:
        print(f"\n[note] {concentration_path} not found - "
              f"run run_layer_concentration.py for the RQ1 concentration numbers.")

    summarize_decoding(read_csv(input_dir / "preference_vector_decoding.csv"))


if __name__ == "__main__":
    main()
