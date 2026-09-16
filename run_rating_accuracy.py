"""
run_rating_accuracy.py  -  How well the models do the task whose activations the
paper analyses.

The activations the paper reads are produced while a model predicts a rating,
so how good those predictions are is part of what the activations mean. Every
run logged its predicted rating next to the true one, so this is computed from
the extraction output directly.

Reported per (model, dataset): the RMSE of the LLM and of two reference
predictors computed on the same held-out items:

  constant       the best constant predictor, i.e. the mean held-out rating of
                 that dataset -- the floor any useful model must beat;
  profile mean   each user's own mean rating over their 50 profile items, the
                 personalised predictor available from the prompt alone.

The profile-mean baseline is computed from the sampled datasets
(src/user_profiles.py).

Usage:
    python run_rating_accuracy.py [--results-dir activations] [--output-dir results]
                                  [--data-dir data]
    # Output: results/rating_accuracy.csv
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
from user_profiles import load_sample, split_users  # noqa: E402


def _rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def dataset_references(dataset, data_dir):
    """Per-user profile mean, the one baseline that needs the sampled interactions."""
    df = load_sample(dataset, data_dir)
    splits = split_users(df)
    return {user: split['profile_mean'] for user, split in splits.items()}


def analyse_experiment(model, dataset, json_path, profile_mean):
    if not json_path.exists():
        print(f"  [skip] {model}/{dataset}: {json_path} not found")
        return None
    with open(json_path) as f:
        predictions = json.load(f).get('predictions') or []
    if not predictions:
        print(f"  [skip] {model}/{dataset}: no predictions in results file")
        return None

    y_true, y_llm, y_profile = [], [], []
    for pred in predictions:
        true_rating = pred.get('true_rating')
        predicted = pred.get('predicted_rating')
        if true_rating is None:
            continue
        if predicted is None:
            continue
        y_true.append(float(true_rating))
        y_llm.append(float(predicted))
        y_profile.append(profile_mean.get(str(pred['user_id']), np.nan))

    if not y_true:
        print(f"  [skip] {model}/{dataset}: no parseable predictions")
        return None

    y_true = np.asarray(y_true)
    constant = float(np.mean(y_true))
    y_profile = np.where(np.isnan(y_profile), constant, y_profile)

    row = {
        'model': model, 'dataset': dataset, 'n_predictions': len(y_true),
        'rmse_llm': _rmse(y_true, y_llm),
        'rmse_constant': _rmse(y_true, np.full_like(y_true, constant)),
        'rmse_profile_mean': _rmse(y_true, y_profile),
    }
    print(f"  [ok]   {model}/{dataset}: RMSE LLM={row['rmse_llm']:.3f} "
          f"constant={row['rmse_constant']:.3f} profile={row['rmse_profile_mean']:.3f}"
          f"  ({len(y_true)} predictions)")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--results-dir', default='activations')
    parser.add_argument('--output-dir', default='results')
    parser.add_argument('--data-dir', default='data')
    parser.add_argument('--only', default=None)
    args = parser.parse_args()

    results_root = Path(args.results_dir)
    print(f"Rating-prediction accuracy over {len(EXPERIMENTS)} experiments\n")

    references = {dataset: dataset_references(dataset, Path(args.data_dir))
                  for dataset in sorted({d for _, d, _ in EXPERIMENTS})}

    rows = []
    for model, dataset, rel_path in EXPERIMENTS:
        if args.only and args.only.lower() not in f'{model}/{dataset}'.lower():
            continue
        try:
            row = analyse_experiment(model, dataset, results_root / rel_path,
                                     references[dataset])
        except Exception:
            print(f"  [FAIL] {model}/{dataset}")
            traceback.print_exc()
            continue
        if row:
            rows.append(row)

    if not rows:
        print(f"\nNo experiments scored - is {results_root}/ populated?")
        return

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / 'rating_accuracy.csv'
    with open(out_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n  wrote {len(rows)} rows to {out_path}")


if __name__ == '__main__':
    main()
