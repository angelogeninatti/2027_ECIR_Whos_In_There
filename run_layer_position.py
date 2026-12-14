#!/usr/bin/env python3
"""
run_layer_position.py  -  Where in the network the user signal sits (paper RQ1,
"The user signal sits in early layers").

For each of the paper's 30 experiments (experiments.py), this averages per-user
consistency C_u^(l) over users into one value per layer, S^(l), and locates the
top-k layers by S^(l) across the network thirds.  It also reports the Pearson
correlation between S^(l) and layer position -- a clearly negative correlation
would mean early layers win the ranking merely because consistency fades with
depth -- and the variance of S^(l) across layers, i.e. how peaked the profile is.

Summaries are printed overall and per domain, which are the numbers quoted in
the RQ1 paragraph "The user signal sits in early layers".  The full S^(l)
profile of every experiment is written to the output CSV, so the summaries can
be recomputed (by summarize_user_modeling_results.py) without re-reading the
activation files.

It reads the S^(l) profile each run stored in its results JSON while it was
executing, which covers every user the run processed.

Usage:
    python run_layer_position.py [--results-dir activations] [--output-dir results]
                                 [--top-layers 10] [--only Qwen3-8B/Clothing]
    # Output: results/layer_position.csv and a stdout summary
"""

import argparse
import csv
import json
import sys
import traceback
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "src"))

from experiments import EXPERIMENTS  # noqa: E402
from user_model_analysis import layer_position_stats  # noqa: E402


def stored_profile(model: str, dataset: str, json_path: Path, top_layers: int):
    """
    Reads the S^(l) profile the run already computed while it was executing
    (src/preference_analysis.py). This covers every user the run processed, so
    it is the profile the paper's numbers were derived from, and it needs no
    activation files.
    """
    if not json_path.exists():
        print(f"  [skip] {model}/{dataset}: {json_path} not found")
        return None

    with open(json_path) as f:
        payload = json.load(f)
    section = payload.get('preference_analysis', {})
    # 'rq4_layer_salience' is the field name the reported runs were written with.
    profile = section.get('layer_consistency_profile') or section.get('rq4_layer_salience', {})
    stats = profile.get('layer_statistics', {})
    if not stats:
        print(f"  [skip] {model}/{dataset}: no stored layer statistics")
        return None

    layer_names = sorted(stats, key=lambda name: int(name.split('_')[1]))
    layer_consistency = [stats[name]['mean_consistency'] for name in layer_names]
    n_users = max(stats[name].get('num_users', 0) for name in layer_names)

    profile = layer_position_stats(layer_consistency, top_k=top_layers)
    print(f"  [ok]   {model}/{dataset}: {n_users} users, {profile['n_layers']} layers, "
          f"top-{profile['top_k']} split "
          f"{profile['top_k_in_first_third']}/{profile['top_k_in_middle_third']}/"
          f"{profile['top_k_in_last_third']}, r={profile['depth_pearson_r']:+.2f}")
    return {'model': model, 'dataset': dataset, 'n_users': n_users, **profile}


def summarize(label: str, rows):
    """
    Aggregates the per-experiment profiles two ways, because the two are easy to
    confuse and differ substantially:

      layer-level      - of all the top-k layers pooled over experiments, what
                         fraction sits in each third of the network;
      experiment-level - in how many experiments each third holds the majority
                         of that experiment's own top-k layers, with the
                         experiments whose top layers split evenly between two
                         thirds counted separately as tied.

    The paper quotes the experiment-level counts.
    """
    first = sum(r['top_k_in_first_third'] for r in rows)
    middle = sum(r['top_k_in_middle_third'] for r in rows)
    last = sum(r['top_k_in_last_third'] for r in rows)
    total = first + middle + last

    brackets = [0, 0, 0]
    ties = 0
    for r in rows:
        counts = [r['top_k_in_first_third'], r['top_k_in_middle_third'],
                  r['top_k_in_last_third']]
        leaders = [i for i, c in enumerate(counts) if c == max(counts)]
        if len(leaders) > 1:
            ties += 1
        else:
            brackets[leaders[0]] += 1

    correlations = [r['depth_pearson_r'] for r in rows
                    if not np.isnan(r['depth_pearson_r'])]
    variances = [r['layer_consistency_variance'] for r in rows]

    print(f"  {label:<12} {len(rows):>3} experiments")
    print(f"    top layers pooled, per third:  "
          f"{100 * first / total:5.1f}% /{100 * middle / total:5.1f}% /{100 * last / total:5.1f}%"
          f"   ({first}/{middle}/{last} layers)")
    print(f"    majority of an experiment's top layers in the first/middle/last third: "
          f"{brackets[0]}/{brackets[1]}/{brackets[2]} experiments"
          f" ({ties} split evenly between two thirds)")
    print(f"    Pearson r vs. depth = {np.mean(correlations):+.3f}"
          f"   var(S) = {np.mean(variances):.1e} "
          f"[{min(variances):.1e}, {max(variances):.1e}]")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--results-dir', default='activations',
                        help='Directory holding the per-experiment extraction output '
                             '(results JSONs plus the activation .npy files).')
    parser.add_argument('--output-dir', default='results',
                        help='Where to write layer_position.csv.')
    parser.add_argument('--top-layers', type=int, default=10,
                        help='How many top-consistency layers to locate per experiment.')
    parser.add_argument('--only', default=None,
                        help='Substring of "Model/Dataset" to profile just some experiments, '
                             'e.g. --only Qwen3-8B/Clothing.')
    args = parser.parse_args()

    results_root = Path(args.results_dir)
    print(f"Layer position of the user signal over {len(EXPERIMENTS)} experiments\n")

    rows = []
    for model, dataset, rel_path in EXPERIMENTS:
        if args.only and args.only.lower() not in f'{model}/{dataset}'.lower():
            continue
        json_path = results_root / rel_path
        try:
            row = stored_profile(model, dataset, json_path, args.top_layers)
        except Exception:
            print(f"  [FAIL] {model}/{dataset}")
            traceback.print_exc()
            continue
        if row:
            rows.append(row)

    if not rows:
        print(f"\nNo experiments profiled - is {results_root}/ populated?")
        return

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / 'layer_position.csv'
    with open(out_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("\nSummary")
    summarize('ALL', rows)
    by_dataset = defaultdict(list)
    for row in rows:
        by_dataset[row['dataset']].append(row)
    for dataset in sorted(by_dataset):
        summarize(dataset, by_dataset[dataset])

    peak_layers = sorted(set(r['top_layer'] for r in rows))
    print(f"\n  Most consistent layer per experiment ranges over layers {peak_layers}")
    print(f"\nResults saved to: {out_path}")


if __name__ == '__main__':
    main()
