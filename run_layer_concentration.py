"""
run_layer_concentration.py  -  How few layers carry the user signal (paper RQ1).

run_layer_position.py answers *where* in the network the user signal sits and
finds it concentrated near the input. That says which third of a network holds
the most consistent layers, but thirds are a coarse unit.

This script answers the complementary question of how concentrated the signal
is: how few layers it takes to account for most of it. It profiles S^(l), the
mean user consistency per layer, as each run stored it while it was executing.

Concentration is measured against each network's own background level, taken to
be its median layer, as in the paper: cosine similarity between high-dimensional
activations has a floor well above zero (every layer looks somewhat consistent
everywhere), and that floor is not evidence of a user signal sitting at any
particular depth; without subtracting it, "half the signal" would land near half
the network by construction. The excess of layer l over that background is
E^(l) = max(S^(l) - median_l S^(l), 0).

Reported per experiment:

  layers_for_50,
  layers_for_90    - how many layers, taken from the strongest down, it takes to
                     reach that share of the total excess
  top1_share,
  top3_share       - the share of the excess held by the strongest layers

Usage:
    python run_layer_concentration.py --results-dir activations
    # Output: results/layer_concentration_consistency.csv and a stdout summary

    python run_layer_concentration.py --from-csv results/layer_position.csv
    # Re-summarizes the per-layer profiles of an earlier run; prints only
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

SHARES = (0.50, 0.90)


def concentration_stats(profile) -> dict:
    """
    Summarizes one per-layer profile: how few layers hold most of it.

    See the module docstring for why the excess is taken over the network's
    median layer rather than over zero.
    """
    profile = np.asarray(profile, dtype=float)
    n_layers = len(profile)
    background = float(np.median(profile))
    excess = np.clip(profile - background, 0.0, None)
    total = float(excess.sum())
    peak = int(np.argmax(profile))

    stats = {
        'n_layers': n_layers,
        'peak_layer': peak,
        'profile': ';'.join(f'{v:.6e}' for v in profile),
    }

    if total <= 0:
        # A flat profile has no peak to localize; concentration is undefined.
        for share in SHARES:
            stats[f'layers_for_{int(100 * share)}'] = -1
        for k in (1, 3):
            stats[f'top{k}_share'] = float('nan')
        return stats

    p = np.sort(excess)[::-1] / total
    cumulative = np.cumsum(p)
    for share in SHARES:
        stats[f'layers_for_{int(100 * share)}'] = int(np.searchsorted(cumulative, share) + 1)
    for k in (1, 3):
        stats[f'top{k}_share'] = float(cumulative[min(k, n_layers) - 1])
    return stats


def stored_consistency_profile(model: str, dataset: str, json_path: Path):
    """
    S^(l) as the run stored it while it was executing (src/preference_analysis.py).
    This is the profile run_layer_position.py reads and the paper's depth numbers
    come from, and it needs no activation files.
    """
    if not json_path.exists():
        print(f"  [skip] {model}/{dataset}: {json_path} not found")
        return None

    with open(json_path) as f:
        payload = json.load(f)
    section = payload.get('preference_analysis', {})
    # 'rq4_layer_salience' is the field name the reported runs were written with.
    saved = section.get('layer_consistency_profile') or section.get('rq4_layer_salience', {})
    layer_stats = saved.get('layer_statistics', {})
    if not layer_stats:
        print(f"  [skip] {model}/{dataset}: no stored layer statistics")
        return None

    layer_names = sorted(layer_stats, key=lambda name: int(name.split('_')[1]))
    profile = [layer_stats[name]['mean_consistency'] for name in layer_names]
    n_users = max(layer_stats[name].get('num_users', 0) for name in layer_names)
    return profile, n_users


def profile_experiment(model, dataset, json_path):
    got = stored_consistency_profile(model, dataset, json_path)
    if got is None:
        return None
    profile, n_users = got

    stats = concentration_stats(profile)
    if stats['layers_for_50'] < 0:
        print(f"  [ok]   {model}/{dataset}: {n_users} users, {stats['n_layers']} layers, "
              f"flat profile")
    else:
        print(f"  [ok]   {model}/{dataset}: {n_users} users, {stats['n_layers']} layers, "
              f"peak at layer {stats['peak_layer']}, "
              f"{stats['layers_for_50']} layers for 50% of the signal")
    return {'model': model, 'dataset': dataset, 'n_users': n_users, **stats}


def summarize(label: str, rows):
    usable = [r for r in rows if r['layers_for_50'] > 0]
    print(f"  {label:<12} {len(rows):>3} experiments")
    if not usable:
        return

    for share in SHARES:
        values = np.array([r[f'layers_for_{int(100 * share)}'] for r in usable], dtype=float)
        print(f"    layers for {int(100 * share):>2}% of the signal: "
              f"mean {values.mean():4.1f}  median {np.median(values):4.1f}  "
              f"range [{int(values.min())}, {int(values.max())}]")
    for k in (1, 3):
        shares = np.array([r[f'top{k}_share'] for r in usable])
        print(f"    share held by the top {k} layer{'s' if k > 1 else ' '}: "
              f"mean {100 * shares.mean():5.1f}%  median {100 * np.median(shares):5.1f}%")


def report(rows, out_path):
    print("\nSummary")
    summarize('ALL', rows)
    by_dataset = defaultdict(list)
    for row in rows:
        by_dataset[row['dataset']].append(row)
    for dataset in sorted(by_dataset):
        summarize(dataset, by_dataset[dataset])
    if out_path:
        print(f"\nResults saved to: {out_path}")


def from_csv(csv_path: Path):
    """
    Recomputes every summary from per-layer profiles saved earlier: either this
    script's own output ('profile') or run_layer_position.py's layer_position.csv
    ('layer_consistency'), which holds the same S^(l) profiles.
    """
    rows = []
    with open(csv_path) as f:
        for record in csv.DictReader(f):
            column = 'profile' if 'profile' in record else 'layer_consistency'
            profile = [float(v) for v in record[column].split(';')]
            rows.append({'model': record['model'], 'dataset': record['dataset'],
                         'n_users': int(record['n_users']), **concentration_stats(profile)})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--results-dir', default='activations',
                        help='Directory holding the per-experiment extraction output.')
    parser.add_argument('--output-dir', default='results',
                        help='Where to write layer_concentration_consistency.csv.')
    parser.add_argument('--only', default=None,
                        help='Substring of "Model/Dataset" to profile just some experiments.')
    parser.add_argument('--from-csv', default=None,
                        help='Re-summarize the per-layer profiles of an earlier run instead of '
                             'recomputing them.')
    args = parser.parse_args()

    if args.from_csv:
        # Re-summarizing is read-only: the per-layer profiles already live in the
        # input file.
        rows = from_csv(Path(args.from_csv))
        print(f"Concentration of the user signal, re-summarized from {args.from_csv} "
              f"({len(rows)} experiments)")
        report(rows, None)
        return

    results_root = Path(args.results_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / 'layer_concentration_consistency.csv'

    print(f"Concentration of the user signal over {len(EXPERIMENTS)} experiments "
          f"(stored S^(l) profiles)\n")

    rows = []
    for model, dataset, rel_path in EXPERIMENTS:
        if args.only and args.only.lower() not in f'{model}/{dataset}'.lower():
            continue
        try:
            row = profile_experiment(model, dataset, results_root / rel_path)
        except Exception:
            print(f"  [FAIL] {model}/{dataset}")
            traceback.print_exc()
            continue
        if row:
            rows.append(row)
            with open(out_path, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)

    if not rows:
        print(f"\nNo experiments profiled - is {results_root}/ populated?")
        return

    report(rows, out_path)


if __name__ == '__main__':
    main()
