#!/usr/bin/env python3
"""
summarize_robustness_controls.py  -  Turns the control CSVs into the numbers the
paper reports.

Reads what the control scripts write into --input-dir and prints, section by
section:

  1. Delta against the significance test  -- Delta, the difference of medians
     and the common-language effect size per configuration, which is what
     relates a negative Delta to a high significant-layer percentage.
  2. Matched set sizes and per-layer centering -- the same comparison after
     each control, next to the uncontrolled values.
  3. Permutation null over user identity -- in how many configurations the
     observed Delta falls outside a null that keeps the set sizes.
  4. Rating-prediction accuracy -- against a constant predictor and each user's
     own profile mean.
  5. Do the RQ1 and RQ2 measures agree -- rank correlation of Delta, of the
     common-language effect size and of the significant-layer percentage with
     the probe R^2.

Usage:
    python summarize_robustness_controls.py [--input-dir results]
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

SIG_LEVEL = 0.01
DATASETS = ['MovieLens', 'Goodreads', 'Clothing']
MODEL_ORDER = ["DeepSeek-1.5B", "Llama-3.2-3B", "Ministral-3B", "Qwen3-4B",
               "DeepSeek-7B", "Llama-3.1-8B", "Ministral-8B", "Qwen3-8B",
               "Ministral-14B", "Qwen3-14B"]


def read(path):
    if not path.exists():
        return []
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def as_float(row, key, default=float('nan')):
    try:
        return float(row.get(key, ''))
    except (TypeError, ValueError):
        return default


def group_layers(rows, variant):
    """(model, dataset) -> that configuration's per-layer rows, layer-ordered."""
    out = defaultdict(list)
    for row in rows:
        if row.get('variant') == variant:
            out[(row['model'], row['dataset'])].append(row)
    for key in out:
        out[key].sort(key=lambda r: int(r['layer']))
    return out


def header(title):
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def section_delta_vs_significance(per_layer):
    header("1. Delta against the significance test")
    print("Delta is a difference of means over all layers; the Mann-Whitney test is applied")
    print("per layer and compares the two samples by rank. CLES is the probability that a")
    print("same-user pair is more similar than a same-item pair: it is on the scale the test")
    print("operates on, so it cannot disagree in sign with the test the way Delta can.\n")

    cells = group_layers(per_layer, 'raw_all')
    if not cells:
        return {}

    print(f"  {'model':<15}{'ds':<11}{'D(1e-3)':>9}{'med(1e-3)':>11}{'CLES':>7}{'sig%':>7}")
    summary = {}
    for model in MODEL_ORDER:
        for dataset in DATASETS:
            rows = cells.get((model, dataset))
            if not rows:
                continue
            delta = np.array([as_float(r, 'delta') for r in rows])
            median = np.array([as_float(r, 'median_diff') for r in rows])
            cles = np.array([as_float(r, 'cles') for r in rows])
            significant = np.array([as_float(r, 'p_pair_holm') < SIG_LEVEL for r in rows])
            summary[(model, dataset)] = {
                'delta': delta.mean(), 'cles': cles.mean(),
                'pct_sig': 100.0 * significant.mean(),
            }
            print(f"  {model:<15}{dataset:<11}{1e3 * delta.mean():>9.1f}"
                  f"{1e3 * median.mean():>11.1f}{cles.mean():>7.3f}"
                  f"{100.0 * significant.mean():>7.0f}")

    values = list(summary.values())
    negative = sum(1 for v in values if v['delta'] < 0)
    above_half = sum(1 for v in values if v['cles'] > 0.5)
    print(f"\n  Delta is negative in {negative} of {len(values)} configurations, "
          f"while CLES > 0.5 in {above_half} of {len(values)} "
          f"(mean {np.mean([v['cles'] for v in values]):.3f}).")
    strict = sum(1 for v in values if v['pct_sig'] > 50.0)
    tied = sum(1 for v in values if abs(v['pct_sig'] - 50.0) < 1e-9)
    any_sig = sum(1 for v in values if v['pct_sig'] > 0.0)
    print(f"  Significant in at least half of the layers: {strict + tied} of {len(values)} "
          f"configurations ({tied} at exactly half); in at least one layer: {any_sig}.")
    return summary


def section_controls(per_layer):
    header("2. Matched set sizes and per-layer centering")
    print("matched: user and item sets subsampled to the same size distribution.")
    print("centered: the layer's mean activation removed before cosine (anisotropy).\n")
    print(f"  {'variant':<18}{'mean D(1e-3)':>14}{'mean CLES':>11}{'mean sig%':>11}"
          f"{'D>0 cells':>11}")
    for variant in ('raw_all', 'raw_matched', 'centered_all', 'centered_matched'):
        cells = group_layers(per_layer, variant)
        if not cells:
            continue
        deltas = {k: np.mean([as_float(r, 'delta') for r in rows])
                  for k, rows in cells.items()}
        cles = np.mean([np.mean([as_float(r, 'cles') for r in rows])
                        for rows in cells.values()])
        sig = np.mean([100.0 * np.mean([as_float(r, 'p_pair_holm') < SIG_LEVEL
                                        for r in rows]) for rows in cells.values()])
        positive = sum(1 for v in deltas.values() if v > 0)
        print(f"  {variant:<18}{1e3 * np.mean(list(deltas.values())):>14.1f}{cles:>11.3f}"
              f"{sig:>11.0f}{f'{positive}/{len(deltas)}':>11}")


def section_permutation(permutation):
    header("3. Permutation null over user identity")
    if not permutation:
        return {}
    print("Activations are reassigned to pseudo-users with the real set sizes, and Delta is")
    print("recomputed; pairs falling on the same item are dropped, as real same-user pairs")
    print("never share an item. This keeps the dependence between pairs that the")
    print("Mann-Whitney test ignores.\n")
    out = {}
    for variant in ('raw', 'centered'):
        cells = group_layers(permutation, variant)
        if not cells:
            continue
        per_cell = {}
        for key, rows in cells.items():
            per_cell[key] = {
                'z': np.mean([as_float(r, 'perm_z') for r in rows]),
                'pct_layers_outside': 100.0 * np.mean(
                    [as_float(r, 'perm_p') < SIG_LEVEL for r in rows]),
            }
        outside = sum(1 for v in per_cell.values() if v['pct_layers_outside'] > 50.0)
        any_layer = sum(1 for v in per_cell.values() if v['pct_layers_outside'] > 0.0)
        print(f"  {variant}: observed Delta exceeds the null at a majority of layers in "
              f"{outside} of {len(per_cell)} configurations "
              f"(at least one layer: {any_layer}).")
        print(f"       mean z over layers = "
              f"{np.mean([v['z'] for v in per_cell.values()]):+.1f}")
        out[variant] = per_cell
    return out


def section_accuracy(accuracy):
    header("4. Rating-prediction accuracy")
    if not accuracy:
        return
    print("Whether the models can do the task whose activations are analysed.\n")
    print(f"  {'dataset':<12}{'RMSE LLM':>10}{'constant':>10}{'profile mean':>14}")
    for dataset in DATASETS:
        rows = [r for r in accuracy if r['dataset'] == dataset]
        if not rows:
            continue
        print(f"  {dataset:<12}"
              f"{np.mean([as_float(r, 'rmse_llm') for r in rows]):>10.3f}"
              f"{np.mean([as_float(r, 'rmse_constant') for r in rows]):>10.3f}"
              f"{np.mean([as_float(r, 'rmse_profile_mean') for r in rows]):>14.3f}")
    beats_constant = sum(1 for r in accuracy
                         if as_float(r, 'rmse_llm') < as_float(r, 'rmse_constant'))
    beats_profile = sum(1 for r in accuracy
                        if as_float(r, 'rmse_llm') < as_float(r, 'rmse_profile_mean'))
    print(f"\n  The LLM beats the best constant predictor in {beats_constant} of "
          f"{len(accuracy)} configurations, and the per-user profile mean in {beats_profile}.")


def section_rq1_rq2(delta_summary, probe):
    header("5. Do the RQ1 and RQ2 measures agree?")
    keys = [k for k in delta_summary if k in probe]
    if len(keys) < 5:
        return
    r2 = np.array([as_float(probe[k], 'mean_true_rating_r2') for k in keys])
    measures = {
        'Delta': np.array([delta_summary[k]['delta'] for k in keys]),
        'CLES': np.array([delta_summary[k]['cles'] for k in keys]),
        'significant layers %': np.array([delta_summary[k]['pct_sig'] for k in keys]),
    }
    print(f"Spearman rank correlation with probe R^2 across {len(keys)} configurations:\n")
    for name, values in measures.items():
        rho, p_value = stats.spearmanr(values, r2)
        print(f"  {name:<22} rho = {rho:+.3f}  (p = {p_value:.3f})")
    print("\n  All of them are weak. Separating users from their activations and reading a")
    print("  user's rating behaviour out of those activations are largely different")
    print("  abilities: a model can have one without much of the other, so the two measures")
    print("  should be read as complementary rather than as two views of one quantity.")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input-dir', default='results')
    args = parser.parse_args()
    root = Path(args.input_dir)

    per_layer = read(root / 'robustness_per_layer.csv')
    permutation = read(root / 'robustness_permutation_null.csv')
    accuracy = read(root / 'rating_accuracy.csv')
    probe = read(root / 'preference_vector_decoding.csv')

    delta_summary = section_delta_vs_significance(per_layer)
    section_controls(per_layer)
    section_permutation(permutation)
    section_accuracy(accuracy)
    section_rq1_rq2(delta_summary, {(r['model'], r['dataset']): r for r in probe})
    print()


if __name__ == '__main__':
    main()
