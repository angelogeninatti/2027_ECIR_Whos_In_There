#!/usr/bin/env python3
"""
run_robustness_controls.py  -  Controls for the RQ1 user-signal comparison.

Runs the comparison behind Delta and the significant-layer percentages
(analyze_user_modeling.py) under four controls, over the stored activations:

  matched set sizes   user sets and item sets are subsampled to the same
                      size distribution, so mean pairwise cosine is not read
                      off sets of structurally different size;
  per-layer centering the layer's mean activation is removed before cosine, so
                      the shared direction of an anisotropic hidden space does
                      not inflate similarity by a depth-dependent amount;
  effect sizes        the common-language effect size of the Mann-Whitney test
                      (the probability that a same-user pair is more similar
                      than a same-item pair) and the difference of medians, on
                      the scale the test operates on, next to Delta;
  dependence          a permutation null over user identity that preserves the
                      set sizes, giving a reference distribution with the same
                      dependence between pairs as the data.

See src/robustness_controls.py for what each control computes.

Usage:
    python run_robustness_controls.py [--results-dir activations] [--output-dir results]
                                      [--max-users 1000] [--perm-users 200]
                                      [--n-perm 1000] [--only Qwen3-8B/Clothing]
    # Output: results/robustness_per_layer.csv
    #         results/robustness_permutation_null.csv
"""

import argparse
import csv
import json
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "src"))

from experiments import EXPERIMENTS, activation_dir  # noqa: E402
from robustness_controls import (  # noqa: E402
    ActivationMatrix,
    _pairs_within,
    compare_layer,
    holm_over_layers,
    matched_groups,
    permutation_null_layer,
)

MIN_USERS = 10
SIG_LEVEL = 0.01


def _subsample_for_permutation(matrix, n_users):
    """
    Rows and groups for the permutation null, restricted to the first `n_users`
    users. The null precomputes a Gram matrix over the entries it is given, so
    it runs on a capped subsample rather than on every user of the experiment.

    Returns the selected rows (indices into the full matrix), the user groups
    and the item groups re-indexed as positions within that subsample, and the
    item code of each selected row.
    """
    keep_users = set(matrix.user_ids[:n_users])
    rows = np.array([i for i, u in enumerate(matrix.user_of_entry) if u in keep_users])
    position = {row: i for i, row in enumerate(rows)}

    def regroup(labels, min_size=2):
        groups = defaultdict(list)
        for row in rows:
            groups[labels[row]].append(position[row])
        return {label: np.asarray(idx) for label, idx in groups.items() if len(idx) >= min_size}

    user_groups = regroup(matrix.user_of_entry)
    item_groups = regroup(matrix.item_of_entry)
    _, codes = np.unique(matrix.item_of_entry[rows], return_inverse=True)
    return rows, user_groups, item_groups, codes


def analyse_experiment(model, dataset, json_path, args):
    if not json_path.exists():
        print(f"  [skip] {model}/{dataset}: {json_path} not found")
        return None

    from main import ExperimentRunner  # imported lazily: only this path needs it

    index = ExperimentRunner._build_activation_index(activation_dir(json_path))
    if not index:
        print(f"  [skip] {model}/{dataset}: no activation files indexed")
        return None

    with open(json_path) as f:
        predictions = json.load(f).get('predictions') or []
    if not predictions:
        print(f"  [skip] {model}/{dataset}: no predictions in results file")
        return None

    matrix = ActivationMatrix(index, predictions, max_users=args.max_users)
    if len(matrix.user_ids) < MIN_USERS:
        print(f"  [skip] {model}/{dataset}: only {len(matrix.user_ids)} usable users")
        return None

    user_groups = matrix.groups(matrix.user_of_entry)
    item_groups = matrix.groups(matrix.item_of_entry)
    if not item_groups:
        print(f"  [skip] {model}/{dataset}: no item is rated by two sampled users")
        return None

    matched_users, matched_items = matched_groups(user_groups, item_groups, seed=args.seed)

    pairs = {
        'all': (_pairs_within(user_groups), _pairs_within(item_groups)),
        'matched': (_pairs_within(matched_users), _pairs_within(matched_items)),
    }

    perm_rows, perm_user_groups, perm_item_groups, perm_item_codes = \
        _subsample_for_permutation(matrix, args.perm_users)
    perm_item_pairs = _pairs_within(perm_item_groups)

    print(f"  [ok]   {model}/{dataset}: {len(matrix.user_ids)} users, "
          f"{matrix.n_entries} activations, {matrix.n_layers} layers, "
          f"{len(item_groups)} item sets "
          f"({pairs['all'][1][0].size} item pairs vs {pairs['all'][0][0].size} user pairs)")

    per_layer = {variant: [] for variant in
                 ('raw_all', 'raw_matched', 'centered_all', 'centered_matched')}
    permutation = {variant: [] for variant in ('raw', 'centered')}

    started = time.time()
    for layer_idx, block in matrix.iter_layer_chunks(budget_bytes=args.memory_budget_gb * 1024 ** 3):
        for col, layer in enumerate(layer_idx):
            vectors = block[:, col, :]
            for center, prefix in ((False, 'raw'), (True, 'centered')):
                for scope in ('all', 'matched'):
                    stats_ = compare_layer(vectors, pairs[scope][0], pairs[scope][1], center)
                    if stats_:
                        per_layer[f'{prefix}_{scope}'].append(
                            {'model': model, 'dataset': dataset, 'layer': layer, **stats_})
            if args.n_perm > 0:
                for center, prefix in ((False, 'raw'), (True, 'centered')):
                    null = permutation_null_layer(
                        vectors[perm_rows], perm_user_groups, perm_item_pairs, center,
                        perm_item_codes, n_perm=args.n_perm, seed=args.seed + layer)
                    permutation[prefix].append(
                        {'model': model, 'dataset': dataset, 'layer': layer, **null})
        del block

    for variant, rows in per_layer.items():
        holm_over_layers(rows, 'p_pair', 'p_pair_holm')

    elapsed = time.time() - started
    summary = []
    for variant, rows in per_layer.items():
        sig = [r for r in rows if r['p_pair_holm'] < SIG_LEVEL]
        delta = np.mean([r['delta'] for r in rows])
        summary.append(f"{variant}: D={1e3 * delta:+.0f}e-3 "
                       f"CLES={np.mean([r['cles'] for r in rows]):.3f} "
                       f"sig={100.0 * len(sig) / len(rows):.0f}%")
    print(f"         {' | '.join(summary)}  ({elapsed:.0f}s)")

    return {
        'per_layer': per_layer,
        'permutation': permutation,
    }


def _write_csv(path, rows):
    if not rows:
        print(f"  (no rows for {path.name}, skipping)")
        return
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"  wrote {len(rows)} rows to {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--results-dir', default='activations',
                        help='Directory holding the per-experiment extraction output '
                             '(results JSONs plus the activation .npy files).')
    parser.add_argument('--output-dir', default='results')
    parser.add_argument('--max-users', type=int, default=1000,
                        help='Users per experiment, as in analyze_user_modeling.py.')
    parser.add_argument('--perm-users', type=int, default=200,
                        help='Users entering the permutation null. It precomputes the '
                             'similarities of all entry pairs, which is quadratic in the '
                             'number of activations, so it runs on a capped subsample.')
    parser.add_argument('--n-perm', type=int, default=1000,
                        help='Permutations per layer (0 disables the permutation null).')
    parser.add_argument('--memory-budget-gb', type=float, default=3.0,
                        help='Resident activations per pass. Experiments larger than this '
                             'are read in several passes over the .npy files.')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--only', default=None,
                        help='Substring of "Model/Dataset" to run just some experiments.')
    args = parser.parse_args()

    results_root = Path(args.results_dir)
    print(f"Robustness controls over {len(EXPERIMENTS)} experiments "
          f"(max {args.max_users} users; permutation null on {args.perm_users} users "
          f"x {args.n_perm} permutations)\n")

    per_layer_rows, permutation_rows = [], []
    for model, dataset, rel_path in EXPERIMENTS:
        if args.only and args.only.lower() not in f'{model}/{dataset}'.lower():
            continue
        try:
            out = analyse_experiment(model, dataset, results_root / rel_path, args)
        except Exception:
            print(f"  [FAIL] {model}/{dataset}")
            traceback.print_exc()
            continue
        if not out:
            continue
        for variant, rows in out['per_layer'].items():
            for row in rows:
                per_layer_rows.append({'model': row['model'], 'dataset': row['dataset'],
                                       'variant': variant,
                                       **{k: v for k, v in row.items()
                                          if k not in ('model', 'dataset')}})
        for variant, rows in out['permutation'].items():
            for row in rows:
                permutation_rows.append({'model': row['model'], 'dataset': row['dataset'],
                                         'variant': variant,
                                         **{k: v for k, v in row.items()
                                            if k not in ('model', 'dataset')}})

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(out_dir / 'robustness_per_layer.csv', per_layer_rows)
    _write_csv(out_dir / 'robustness_permutation_null.csv', permutation_rows)
    print(f"\nDone. Summarize with: python summarize_robustness_controls.py "
          f"--input-dir {args.output_dir}")


if __name__ == '__main__':
    main()
