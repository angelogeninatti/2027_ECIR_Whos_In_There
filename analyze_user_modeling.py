#!/usr/bin/env python3
"""
analyze_user_modeling.py
-------------------------
Driver for the paper's RQ1/RQ2 analyses that read the per-(user, item)
activation files (see src/user_model_analysis.py for the underlying methods):

  1. item_confound_control       - same-user pairs vs. item-controlled pairs
                                    (RQ1: Delta and % significant layers)
  2. preference_vector_decoding  - read a user's rating behaviour out of their
                                    preference vector (RQ2: R^2)

The depth of the user signal (RQ1, "The user signal sits in early layers") is
computed by run_layer_position.py instead, which reads the per-layer profile
each run stored while it was executing.

The experiments and their labels come from experiments.py. Any whose results
JSON or activation files are absent under --results-dir is skipped with a
warning, so this can be run over whatever part of the extraction output is
available locally.

Usage:
    python analyze_user_modeling.py [--results-dir activations] [--max-users 1000]
                                     [--output-dir results]
"""

import argparse
import csv
import json
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from experiments import EXPERIMENTS, activation_dir  # noqa: E402
from main import ExperimentRunner  # noqa: E402
from user_model_analysis import (  # noqa: E402
    UserActivationStore,
    item_confound_control,
    preference_vector_decoding,
)
from utils import send_notification  # noqa: E402

MIN_USERS = 10


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results-dir', default='activations',
                        help='Directory holding the per-experiment extraction output '
                             '(results JSONs plus the activation .npy files).')
    parser.add_argument('--max-users', type=int, default=1000,
                        help='Users per experiment. The reported numbers use 1000, '
                             'i.e. every user the sampling protocol provides.')
    parser.add_argument('--output-dir', default='results')
    parser.add_argument('--early-layer-fraction', type=float, default=0.2,
                        help='Depth fraction used to pick the layer for preference-vector '
                             'decoding; RQ1 locates the user signal in the early layers.')
    parser.add_argument('--only', default=None,
                        help='Substring of "Model/Dataset" to analyze just some '
                             'experiments, e.g. --only Qwen3-8B/Clothing.')
    args = parser.parse_args()

    results_root = Path(args.results_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    send_notification(f"User-modeling analysis starting: {len(EXPERIMENTS)} experiments "
                      f"to scan (max_users={args.max_users})")

    confound_rows = []
    decoding_rows = []
    n_ok, n_skipped, failed = 0, 0, []

    for model, dataset, rel_path in EXPERIMENTS:
        label = f"{model}/{dataset}"
        if args.only and args.only.lower() not in label.lower():
            continue

        json_path = results_root / rel_path
        if not json_path.exists():
            print(f"  [skip] {label}: {json_path} not found")
            n_skipped += 1
            continue

        try:
            activation_index = ExperimentRunner._build_activation_index(activation_dir(json_path))
            if not activation_index:
                print(f"  [skip] {label}: no activation files indexed")
                n_skipped += 1
                continue

            with open(json_path) as f:
                payload = json.load(f)
            predictions = payload.get('predictions') or []
            if not predictions:
                print(f"  [skip] {label}: no predictions in results file")
                n_skipped += 1
                continue

            store = UserActivationStore(activation_index, predictions, max_users=args.max_users)
            if len(store.user_ids) < MIN_USERS:
                print(f"  [skip] {label}: only {len(store.user_ids)} usable users "
                      f"(the activation index may not cover this experiment's IDs)")
                n_skipped += 1
                continue

            print(f"  [ok]   {label}: {len(store.user_ids)} users, "
                  f"{len(store.layer_names)} layers")

            # 1. Same-user pairs vs. item-controlled pairs, summarized across layers
            confound = item_confound_control(store)
            n_layers = len(confound)
            p_holm = [v['within_gt_same_item_p_holm'] for v in confound.values()]
            n_sig = sum(1 for p in p_holm if p == p and p < 0.01)  # p == p: not NaN

            confound_rows.append({
                'model': model,
                'dataset': dataset,
                # The paper's Delta is within_user_mean - between_user_same_item_mean.
                'within_user_mean': sum(v['within_user_mean'] for v in confound.values()) / n_layers,
                'between_user_same_item_mean': sum(v['between_user_same_item_mean'] for v in confound.values()) / n_layers,
                'pct_layers_within_gt_same_item_sig': 100.0 * n_sig / n_layers,
            })

            # 2. Preference-vector decoding at an early layer
            n_layers_total = len(store.layer_names)
            layer_idx = max(0, min(n_layers_total - 1,
                                   int(args.early_layer_fraction * (n_layers_total - 1))))
            layer_name = store.layer_names[layer_idx]
            decoding = preference_vector_decoding(store, layer_name)
            decoding_rows.append({
                'model': model,
                'dataset': dataset,
                'layer': layer_name,
                **decoding,
            })

            n_ok += 1
        except Exception as e:
            print(f"[FAIL] {label}")
            traceback.print_exc()
            failed.append(label)
            send_notification(f"User-modeling analysis FAILED on {label}: {type(e).__name__}: {e}")
            continue

    _write_csv(output_dir / 'item_confound_control.csv', confound_rows)
    _write_csv(output_dir / 'preference_vector_decoding.csv', decoding_rows)

    print(f"\nWrote results to {output_dir}/")

    summary = (f"User-modeling analysis finished: {n_ok} experiments completed, "
               f"{n_skipped} skipped, {len(failed)} failed"
               + (f" ({', '.join(failed)})" if failed else "") + f". Results: {output_dir}/")
    print(summary)
    send_notification(summary)


def _write_csv(path: Path, rows):
    if not rows:
        print(f"  (no rows for {path.name}, skipping)")
        return
    fieldnames = list(rows[0].keys())
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"  wrote {len(rows)} rows to {path}")


if __name__ == '__main__':
    main()
