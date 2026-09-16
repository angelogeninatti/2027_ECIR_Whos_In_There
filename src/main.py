"""
Main experiment runner: builds prompts from a user's rating profile, queries
an LLM for a predicted rating, and extracts per-layer hidden-state
activations for the final token.
"""

import yaml
import json
import os
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from typing import Dict, List
import argparse
import gc
from scipy import stats
from collections import defaultdict
import hashlib
import csv
from datetime import datetime

from datasets import get_dataset_loader, get_valid_users
from llm_interface import LLMInterface
from metrics import ActivationMetrics, compute_activation_similarity
from preference_analysis import PreferenceAnalyzer
from checkpoint import CheckpointManager, find_or_create_experiment_id
from utils import send_notification


class ExperimentRunner:
    """Main experiment orchestrator."""

    def __init__(self, config_path: str = "config.yaml", resume: bool = True, output_dir: str = None):
        """Initialize experiment with configuration."""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        # Use RESULTS_DIR environment variable if set (for Docker), otherwise use config
        results_dir = os.environ.get('RESULTS_DIR', self.config['output']['results_dir'])
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(exist_ok=True, parents=True)

        # Dedicated output directory for final results, plots, and tables
        if output_dir is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_dir = f"final_pipeline_results_{timestamp}"
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True, parents=True)
        (self.output_dir / "plots").mkdir(exist_ok=True)
        (self.output_dir / "pvalues").mkdir(exist_ok=True)
        print(f"Output directory: {self.output_dir.resolve()}")

        self.all_results = []
        self.model_results = {}
        self.resume = resume
        self._exp_prefix = "experiment"  # Set per-experiment before analysis calls

    def _get_sample_filename(self, dataset_name: str, num_users: int,
                            user_model_size: int, max_items_per_user: int) -> Path:
        """Generate filename for sampled dataset based on parameters."""
        # Create a hash of parameters to ensure uniqueness
        params_str = f"{dataset_name}_{num_users}_{user_model_size}_{max_items_per_user}"
        param_hash = hashlib.md5(params_str.encode()).hexdigest()[:8]

        # Use DATA_DIR environment variable if set (for Docker), otherwise use "data"
        data_dir = Path(os.environ.get('DATA_DIR', 'data'))
        samples_dir = data_dir / "sampled_datasets"
        samples_dir.mkdir(exist_ok=True, parents=True)

        filename = f"sample_{dataset_name}_{num_users}users_{param_hash}.parquet"
        return samples_dir / filename

    def _load_or_create_sample(self, df, dataset_name: str, valid_users: List,
                               num_users: int, user_model_size: int,
                               max_items_per_user: int):
        """Load sampled dataset from file or create and save it."""
        sample_file = self._get_sample_filename(dataset_name, num_users,
                                                user_model_size, max_items_per_user)

        if sample_file.exists():
            print(f"Loading sampled dataset from: {sample_file}")
            sampled_df = pd.read_parquet(sample_file)
            sampled_users = sampled_df['user_id'].unique()
            print(f"Loaded {len(sampled_users)} users with {len(sampled_df)} interactions")
            return sampled_df, sampled_users

        # Create new sample
        print(f"Creating new sample (will be saved to {sample_file})")
        np.random.seed(42)  # Fixed seed for reproducibility
        sampled_users = np.random.choice(valid_users, num_users, replace=False)
        print(f"Sampled {num_users} users")

        # Filter to sampled users
        sampled_df = df[df['user_id'].isin(sampled_users)].copy()
        print(f"Filtered dataset: {len(sampled_df)} interactions from sampled users")

        # Trim to only keep necessary interactions per user
        max_interactions_per_user = user_model_size + max_items_per_user
        print(f"Trimming to max {max_interactions_per_user} interactions per user...")

        trimmed_dfs = []
        for user_id in tqdm(sampled_users, desc="Trimming user interactions"):
            user_df = sampled_df[sampled_df['user_id'] == user_id]
            # Keep only the first max_interactions_per_user interactions
            # (sorted by timestamp if available, otherwise keep as-is)
            if len(user_df) > max_interactions_per_user:
                if 'timestamp' in user_df.columns:
                    user_df = user_df.sort_values('timestamp').head(max_interactions_per_user)
                else:
                    user_df = user_df.head(max_interactions_per_user)
            trimmed_dfs.append(user_df)

        sampled_df = pd.concat(trimmed_dfs, ignore_index=True)
        print(f"Trimmed dataset: {len(sampled_df)} interactions")

        # Save to file
        print(f"Saving sampled dataset to: {sample_file}")
        sampled_df.to_parquet(sample_file, index=False)
        print(f"Sample saved successfully")

        return sampled_df, sampled_users

    def run_single_model_experiment(self, model_config: Dict, dataset_name: str,
                                   dataset_path: str) -> Dict:
        """
        Run experiment for a single model on a dataset.

        Args:
            model_config: Model configuration
            dataset_name: Name of the dataset
            dataset_path: Path to dataset

        Returns:
            Experiment results
        """
        print(f"\n{'='*70}")
        print(f"Running experiment: {model_config['name']} on {dataset_name}")
        print(f"{'='*70}")

        # Initialize checkpoint manager
        # Find existing checkpoint or create new one
        experiment_id = find_or_create_experiment_id(self.results_dir, model_config['name'], dataset_name)
        checkpoint = CheckpointManager(self.results_dir, experiment_id)

        # Check if already completed
        if checkpoint.is_completed():
            if not self.resume:
                print(f"\n✓ Experiment already completed. Skipping.")
                print(f"  Use --resume to run analysis on existing results.")
                return {}
            else:
                # Load results and run analysis only
                print(f"\n✓ Checkpoint already completed. Loading results for analysis...")
                experiment_results = checkpoint.load_existing_results()
                print(f"  Loaded {len(experiment_results)} predictions")

                if len(experiment_results) == 0:
                    print("  No results found in checkpoint")
                    return {}

                # Skip to analysis phase
                print(f"\n\nProcessed {len(experiment_results)} predictions")

                # Reload activations and profile user consistency per layer
                print(f"\n{'='*70}")
                print("User Consistency Analysis")
                print(f"{'='*70}")

                preference_analyzer = PreferenceAnalyzer()

                # Reload activations from disk
                print("Reloading saved activations...")
                activations_loaded = 0
                activations_missing = 0

                for result in experiment_results:
                    act_path = self.results_dir / f"activations_{model_config['name']}_{result['user_id']}_{result['item_id']}.npy"
                    if act_path.exists():
                        activations = np.load(act_path, allow_pickle=True)
                        # Activations are saved as 0-d array containing dict, extract it
                        if isinstance(activations, np.ndarray) and activations.dtype == object:
                            activations = activations.item()
                        preference_analyzer.add_user_item_activations(
                            result['user_id'], result['item_id'], activations
                        )
                        activations_loaded += 1
                    else:
                        activations_missing += 1

                print(f"  Loaded {activations_loaded} activation files")
                if activations_missing > 0:
                    print(f"  Missing {activations_missing} activation files")

                if activations_loaded > 0:
                    preference_report = preference_analyzer.generate_report()
                else:
                    print("  No activations found, skipping preference analysis")
                    preference_report = {}

                # Compile results
                model_results = {
                    'model_name': model_config['name'],
                    'dataset_name': dataset_name,
                    'num_users': len(set(r['user_id'] for r in experiment_results)),
                    'num_predictions': len(experiment_results),
                    'preference_analysis': preference_report,
                    'predictions': experiment_results
                }

                print(f"\nAnalysis complete for checkpoint: {checkpoint.checkpoint_dir}")
                return model_results

        # Load existing results if resuming
        if self.resume and checkpoint.total_predictions > 0:
            print(f"\n→ Resuming from checkpoint...")

        # Get experiment parameters
        user_model_size = self.config['experiment']['user_model_size']
        max_items_per_user = self.config['experiment']['max_items_per_user']
        min_items = user_model_size + max_items_per_user

        # Check if we have a saved sample
        sample_file = self._get_sample_filename(
            dataset_name,
            self.config['experiment']['num_users'],
            user_model_size,
            max_items_per_user
        )

        if sample_file.exists():
            # Load sampled dataset directly (no need for original dataset)
            print(f"\nLoading dataset: {dataset_name} (from cached sample)")
            df, sampled_users = self._load_or_create_sample(
                None, dataset_name, None,
                self.config['experiment']['num_users'],
                user_model_size,
                max_items_per_user
            )
            num_users = len(sampled_users)

            # Create a minimal loader instance just to get rating info (doesn't validate path exists)
            from datasets import DatasetLoader
            loader = DatasetLoader.__new__(DatasetLoader)
            loader.path = Path(dataset_path)
        else:
            # Load full dataset, sample, and save
            print(f"\nLoading dataset: {dataset_name}")
            loader = get_dataset_loader(dataset_name, dataset_path)
            df = loader.load()
            print(f"Dataset loaded: {len(df)} interactions")

            # Get valid users
            valid_users = get_valid_users(df, min_items)
            print(f"Valid users: {len(valid_users)}")

            # Sample and save
            num_users = min(self.config['experiment']['num_users'], len(valid_users))
            df, sampled_users = self._load_or_create_sample(
                df, dataset_name, valid_users,
                num_users,
                user_model_size,
                max_items_per_user
            )

        # Get rating range information from the sampled dataset
        rating_info = loader.get_rating_info(df)
        print(f"Rating range: [{rating_info['min_rating']}, {rating_info['max_rating']}]")
        print(f"Unique values: {rating_info['unique_ratings']}")

        # Force garbage collection to free memory
        gc.collect()

        # Load LLM with generation parameters and rating info
        print(f"\nLoading model: {model_config['name']}")
        gen_config = self.config.get('generation', {})
        llm = LLMInterface(
            model_config['path'],
            temperature=gen_config.get('temperature', 0.7),
            max_new_tokens=gen_config.get('max_new_tokens', 150),
            max_retries=gen_config.get('max_retries', 3),
            retry_temperature=gen_config.get('retry_temperature', 0.3),
            rating_info=rating_info
        )

        # Determine dataset type for prompting
        dataset_type = "movie" if "movielens" in dataset_name else \
                      "book" if "goodreads" in dataset_name else "product"

        # Initialize analyzers
        preference_analyzer = PreferenceAnalyzer()

        # Load existing results if resuming
        experiment_results = checkpoint.load_existing_results() if self.resume else []

        # Get batch size from config (default to 8)
        batch_size = self.config.get('generation', {}).get('batch_size', 8)
        print(f"Using batch size: {batch_size}")

        # Process each user
        for user_id in tqdm(sampled_users, desc="Processing users"):
            # Skip if user already fully processed
            if checkpoint.is_user_processed(str(user_id)):
                continue

            user_model, test_items = loader.prepare_user_data(
                df, user_id,
                self.config['experiment']['user_model_size'],
                self.config['experiment']['max_items_per_user']
            )

            if not user_model or not test_items:
                checkpoint.mark_user_complete(str(user_id))
                continue

            # Filter out already processed items
            unprocessed_items = [
                item for item in test_items
                if not checkpoint.is_item_processed(str(user_id), item['item_id'])
            ]

            if not unprocessed_items:
                checkpoint.mark_user_complete(str(user_id))
                continue

            # Build prompts for all unprocessed items
            prompts = []
            for test_item in unprocessed_items:
                prompt = llm.build_prompt(user_model, test_item, dataset_type)
                prompts.append(prompt)

            try:
                # Process all items in batches
                batch_results = llm.query_batch_with_activations(
                    prompts,
                    batch_size=batch_size
                )

                # Process results for each item
                for test_item, (response, activations) in zip(unprocessed_items, batch_results):
                    # Skip if parsing failed
                    if response is None or activations is None:
                        print(f"  Skipping item {test_item['item_id']} due to parsing failure")
                        checkpoint.mark_item_processed(str(user_id), test_item['item_id'])
                        continue

                    predicted_rating = response.get('predicted_rating',
                                                        (rating_info['min_rating'] + rating_info['max_rating']) / 2.0)
                    true_rating = test_item['rating']

                    # Per-layer and inter-layer activation statistics
                    layer_metrics = ActivationMetrics.compute_all_layers_metrics(activations)
                    inter_metrics = ActivationMetrics.compute_inter_layer_metrics(activations)

                    features = ActivationMetrics.flatten_metrics(layer_metrics, inter_metrics)

                    # Store result
                    result = {
                        'user_id': str(user_id),
                        'item_id': test_item['item_id'],
                        'item_name': test_item['item_name'],
                        'true_rating': true_rating,
                        'predicted_rating': predicted_rating,
                        'features': features,
                        'layer_metrics': layer_metrics,
                        'inter_metrics': inter_metrics,
                        'explanation': response.get('explanation', '')
                    }

                    experiment_results.append(result)

                    # Save to checkpoint incrementally
                    checkpoint.save_prediction_result(result)

                    # Add to the per-layer user-consistency profile
                    preference_analyzer.add_user_item_activations(
                        str(user_id), test_item['item_id'], activations
                    )

                    # Optionally save activations
                    if self.config['activations']['save_activations']:
                        act_path = self.results_dir / f"activations_{model_config['name']}_{user_id}_{test_item['item_id']}.npy"
                        np.save(act_path, activations)

            except Exception as e:
                print(f"\nError processing user {user_id}: {e}")
                import traceback
                traceback.print_exc()
                # Mark items as processed to avoid infinite loop on persistent errors
                for test_item in unprocessed_items:
                    checkpoint.mark_item_processed(str(user_id), test_item['item_id'])
                continue

            # Mark user as complete
            checkpoint.mark_user_complete(str(user_id))

        # Clean up LLM
        llm.cleanup()

        print(f"\n\nProcessed {len(experiment_results)} predictions")

        # Set experiment prefix for output file naming
        self._exp_prefix = f"{model_config['name']}_{dataset_name}"

        # Per-layer user-consistency profile
        print(f"\n{'='*70}")
        print("User Consistency Analysis")
        print(f"{'='*70}")
        preference_report = preference_analyzer.generate_report()

        # Compile results
        model_results = {
            'model_name': model_config['name'],
            'dataset_name': dataset_name,
            'num_users': num_users,
            'num_predictions': len(experiment_results),
            'preference_analysis': preference_report,
            'predictions': experiment_results
        }

        # Save results
        results_file = self.results_dir / f"results_{model_config['name']}_{dataset_name}.json"
        with open(results_file, 'w') as f:
            # Convert numpy types for JSON serialization
            serializable_results = self._make_serializable(model_results)
            json.dump(serializable_results, f, indent=2)

        print(f"\nResults saved to: {results_file}")

        # Finalize checkpoint
        checkpoint.finalize()
        print(f"Checkpoint finalized: {checkpoint.checkpoint_dir}")

        # Send notification that dataset is complete
        notification_msg = f"Dataset completed: {model_config['name']} on {dataset_name} - {len(experiment_results)} predictions"
        send_notification(notification_msg)

        return model_results

    @staticmethod
    def _build_activation_index(exp_dir: Path) -> Dict[tuple, Path]:
        """
        Index .npy activation files by (user_id, item_id) for fast lookup.
        The last two underscore-separated tokens in the filename stem are always
        user_id and item_id. IDs are opaque strings (numeric for MovieLens, but
        alphanumeric hashes/ASINs for Amazon and Goodreads) so they are kept as-is
        rather than validated as integers.
        """
        index = {}
        for npy_file in exp_dir.rglob("activations_*.npy"):
            parts = npy_file.stem.split('_')
            if len(parts) < 3:
                continue
            item_id = parts[-1]
            user_id = parts[-2]
            index[(user_id, item_id)] = npy_file
        return index

    def load_experiment_results(self, experiment_ids: List[str]) -> Dict[str, Dict]:
        """
        Load results from existing experiment directories.

        Args:
            experiment_ids: List of experiment IDs to load

        Returns:
            Dictionary mapping experiment_id to loaded results
        """
        loaded_results = {}

        for exp_id in experiment_ids:
            exp_dir = self.results_dir / exp_id

            # Handle nested directory structure (like experiment_20260120_155514/experiment_20260120_155514)
            if not exp_dir.exists():
                print(f"Warning: Experiment directory not found: {exp_dir}")
                continue

            # Find results JSON files in the experiment directory (including nested)
            results_files = list(exp_dir.rglob("results_*.json"))

            if not results_files:
                print(f"Warning: No results files found in {exp_id}")
                continue

            # Load ALL results files (one experiment dir may have multiple datasets)
            for results_file in sorted(results_files):
                print(f"Loading results from: {results_file}")

                try:
                    with open(results_file, 'r') as f:
                        results_data = json.load(f)

                    # Skip files with no predictions
                    if results_data.get('num_predictions', 0) == 0:
                        print(f"  Skipping (0 predictions): {results_file.name}")
                        continue

                    # Extract key information
                    exp_name = f"{results_data.get('model_name', 'unknown')}_{results_data.get('dataset_name', 'unknown')}"
                    # Attach the experiment directory so callers can locate .npy files
                    results_data['_exp_dir'] = exp_dir
                    loaded_results[exp_name] = results_data

                    print(f"  ✓ Loaded: {exp_name}")
                    print(f"    Predictions: {results_data.get('num_predictions', 0)}")

                except Exception as e:
                    print(f"Error loading {results_file}: {e}")
                    continue

        return loaded_results

    def run_all_experiments(self):
        """Run experiments for all configured models and datasets."""
        # Get enabled datasets
        enabled_datasets = [
            (name, config['path'])
            for name, config in self.config['datasets'].items()
            if config['enabled']
        ]

        if not enabled_datasets:
            print("No datasets enabled in configuration!")
            return

        # Run experiments for each model
        for model_config in self.config['models']:
            for dataset_name, dataset_path in enabled_datasets:
                results = self.run_single_model_experiment(
                    model_config, dataset_name, dataset_path
                )
                self.model_results[model_config['name']] = results

        # Generate final summary
        self._generate_summary()

    def _generate_summary(self):
        """Generate overall summary of all experiments."""
        summary_path = self.results_dir / "summary.txt"

        def _write_summary(f):
            f.write("="*70 + "\n")
            f.write("ACTIVATION EXTRACTION - SUMMARY\n")
            f.write("="*70 + "\n\n")

            for model_name, results in self.model_results.items():
                f.write(f"\nModel: {model_name}\n")
                f.write(f"Dataset: {results['dataset_name']}\n")
                f.write(f"Predictions: {results['num_predictions']}\n")

                f.write("\n" + "-"*70 + "\n")

        with open(summary_path, 'w') as f:
            _write_summary(f)
        print(f"\nSummary saved to: {summary_path}")

        # Also write to dedicated output directory
        output_summary_path = self.output_dir / "summary.txt"
        with open(output_summary_path, 'w') as f:
            f.write(f"Output directory: {self.output_dir.resolve()}\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            _write_summary(f)
        print(f"Summary also saved to: {output_summary_path}")


    def _make_serializable(self, obj):
        """Convert numpy types to Python native types for JSON serialization."""
        if isinstance(obj, dict):
            return {key: self._make_serializable(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [self._make_serializable(item) for item in obj]
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.int64, np.int32)):
            return int(obj)
        elif isinstance(obj, (np.float64, np.float32)):
            return float(obj)
        elif isinstance(obj, np.bool_):
            return bool(obj)
        else:
            return obj


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Activation-extraction pipeline for LLM-based recommendation")
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--resume', action='store_true', default=True,
                       help='Resume from checkpoint if available (default: True)')
    parser.add_argument('--no-resume', action='store_false', dest='resume',
                       help='Start fresh, ignoring existing checkpoints')
    parser.add_argument('--list-checkpoints', action='store_true',
                       help='List all available checkpoints and exit')
    parser.add_argument('--output-dir', type=str, default=None,
                       help='Directory for final results, plots, and tables '
                            '(default: final_pipeline_results_YYYYMMDD_HHMMSS)')
    args = parser.parse_args()

    # List checkpoints if requested
    if args.list_checkpoints:
        from checkpoint import CheckpointManager
        results_dir = Path('results')
        checkpoints = CheckpointManager.list_checkpoints(results_dir)
        if checkpoints:
            print("\nAvailable checkpoints:")
            for exp_id in checkpoints:
                info = CheckpointManager.get_checkpoint_info(results_dir, exp_id)
                if info:
                    print(f"\n  Experiment ID: {exp_id}")
                    print(f"    Predictions: {info['total_predictions']}")
                    print(f"    Users: {info['processed_users']}")
                    if info.get('last_updated'):
                        import time
                        ts = time.strftime('%Y-%m-%d %H:%M:%S',
                                         time.localtime(info['last_updated']))
                        print(f"    Last updated: {ts}")
        else:
            print("\nNo checkpoints found.")
        return

    print("="*70)
    print("ACTIVATION EXTRACTION")
    print("Analyzing activation patterns for recommendation accuracy")
    if args.resume:
        print("Mode: RESUME (will continue from checkpoints if available)")
    else:
        print("Mode: FRESH START (ignoring existing checkpoints)")
    print("="*70)

    runner = ExperimentRunner(args.config, resume=args.resume, output_dir=args.output_dir)
    runner.run_all_experiments()

    print("\n" + "="*70)
    print("ALL EXPERIMENTS COMPLETED")
    print("="*70)


if __name__ == "__main__":
    main()
