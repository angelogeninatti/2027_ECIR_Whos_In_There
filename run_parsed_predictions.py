"""
run_parsed_predictions.py  -  How many test predictions of each run could be
parsed.

Each run asks for 10 held-out ratings from each of 1,000 users; answers whose
rating cannot be parsed are discarded. The number kept per (model, dataset) is
what the online appendix (A.7) turns into the share of discarded answers, which
the number-of-test-items control of the RQ2 probe depends on.

A prediction counts as parsed when the run logged both its predicted and its
true rating.

Usage:
    python run_parsed_predictions.py [--results-dir activations] [--output-dir results]
    # Output: results/parsed_predictions.csv
"""

import argparse
import csv
import json
import traceback
from pathlib import Path

from experiments import EXPERIMENTS


def count_experiment(model, dataset, json_path):
    if not json_path.exists():
        print(f"  [skip] {model}/{dataset}: {json_path} not found")
        return None
    with open(json_path) as f:
        predictions = json.load(f).get('predictions') or []
    n = sum(1 for p in predictions
            if p.get('true_rating') is not None and p.get('predicted_rating') is not None)
    if not n:
        print(f"  [skip] {model}/{dataset}: no parseable predictions")
        return None
    print(f"  [ok]   {model}/{dataset}: {n} parsed predictions")
    return {'model': model, 'dataset': dataset, 'n_predictions': n}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--results-dir', default='activations')
    parser.add_argument('--output-dir', default='results')
    parser.add_argument('--only', default=None)
    args = parser.parse_args()

    results_root = Path(args.results_dir)
    print(f"Parsed predictions over {len(EXPERIMENTS)} experiments\n")

    rows = []
    for model, dataset, rel_path in EXPERIMENTS:
        if args.only and args.only.lower() not in f'{model}/{dataset}'.lower():
            continue
        try:
            row = count_experiment(model, dataset, results_root / rel_path)
        except Exception:
            print(f"  [FAIL] {model}/{dataset}")
            traceback.print_exc()
            continue
        if row:
            rows.append(row)

    if not rows:
        print(f"\nNo experiments counted - is {results_root}/ populated?")
        return

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / 'parsed_predictions.csv'
    with open(out_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['model', 'dataset', 'n_predictions'])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n  wrote {len(rows)} rows to {out_path}")


if __name__ == '__main__':
    main()
