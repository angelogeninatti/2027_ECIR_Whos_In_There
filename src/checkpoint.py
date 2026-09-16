"""
Checkpoint manager for resumable experiments.
Saves progress incrementally and allows resuming from interruptions.
"""

import json
from pathlib import Path
from typing import Dict, List, Set, Optional
import time


class CheckpointManager:
    """Manages experiment checkpoints for resume capability."""

    def __init__(self, results_dir: Path, experiment_id: str):
        """
        Initialize checkpoint manager.

        Args:
            results_dir: Directory to save checkpoints
            experiment_id: Unique identifier for this experiment run
        """
        self.results_dir = Path(results_dir)
        self.experiment_id = experiment_id
        self.checkpoint_dir = self.results_dir / "checkpoints" / experiment_id
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.progress_file = self.checkpoint_dir / "progress.json"
        self.results_file = self.checkpoint_dir / "results.jsonl"

        # Track processed items
        self.processed_users: Set[str] = set()
        self.processed_items: Dict[str, Set[str]] = {}  # user_id -> set of item_ids
        self.total_predictions = 0

        # Load existing progress if resuming
        self._load_progress()

    def _load_progress(self):
        """Load existing progress from checkpoint."""
        if self.progress_file.exists():
            try:
                with open(self.progress_file, 'r') as f:
                    data = json.load(f)
                    self.processed_users = set(data.get('processed_users', []))
                    self.processed_items = {
                        user_id: set(items)
                        for user_id, items in data.get('processed_items', {}).items()
                    }
                    self.total_predictions = data.get('total_predictions', 0)
                    print(f"\n✓ Resuming from checkpoint:")
                    print(f"  - Processed users: {len(self.processed_users)}")
                    print(f"  - Total predictions: {self.total_predictions}")
            except Exception as e:
                print(f"Warning: Could not load checkpoint progress: {e}")
                print("Starting fresh experiment.")

    def _save_progress(self):
        """Save current progress to checkpoint."""
        progress_data = {
            'processed_users': list(self.processed_users),
            'processed_items': {
                user_id: list(items)
                for user_id, items in self.processed_items.items()
            },
            'total_predictions': self.total_predictions,
            'last_updated': time.time()
        }

        # Write atomically (write to temp file, then rename)
        temp_file = self.progress_file.with_suffix('.tmp')
        with open(temp_file, 'w') as f:
            json.dump(progress_data, f, indent=2)
        temp_file.replace(self.progress_file)

    def is_user_processed(self, user_id: str) -> bool:
        """Check if user has been fully processed."""
        return user_id in self.processed_users

    def is_item_processed(self, user_id: str, item_id: str) -> bool:
        """Check if specific user-item pair has been processed."""
        return user_id in self.processed_items and item_id in self.processed_items[user_id]

    def save_prediction_result(self, result: Dict):
        """
        Save a single prediction result incrementally.

        Args:
            result: Prediction result dictionary
        """
        # Append to JSONL file (one JSON object per line)
        with open(self.results_file, 'a') as f:
            json.dump(self._make_serializable(result), f)
            f.write('\n')

        # Update tracking
        user_id = result['user_id']
        item_id = result['item_id']

        if user_id not in self.processed_items:
            self.processed_items[user_id] = set()
        self.processed_items[user_id].add(item_id)

        self.total_predictions += 1

        # Save progress periodically (every 10 predictions)
        if self.total_predictions % 10 == 0:
            self._save_progress()

    def mark_item_processed(self, user_id: str, item_id: str):
        """Mark a specific user-item pair as processed (for error handling)."""
        if user_id not in self.processed_items:
            self.processed_items[user_id] = set()
        self.processed_items[user_id].add(item_id)

    def mark_user_complete(self, user_id: str):
        """Mark a user as fully processed."""
        self.processed_users.add(user_id)
        self._save_progress()

    def load_existing_results(self) -> List[Dict]:
        """
        Load all existing results from checkpoint.

        Returns:
            List of prediction result dictionaries
        """
        results = []

        if self.results_file.exists():
            with open(self.results_file, 'r') as f:
                for line in f:
                    if line.strip():
                        try:
                            results.append(json.loads(line))
                        except json.JSONDecodeError:
                            continue

        return results

    def finalize(self):
        """Finalize checkpoint (called when experiment completes)."""
        self._save_progress()

        # Create a completion marker
        completion_file = self.checkpoint_dir / "COMPLETED"
        with open(completion_file, 'w') as f:
            f.write(json.dumps({
                'completed_at': time.time(),
                'total_predictions': self.total_predictions,
                'total_users': len(self.processed_users)
            }, indent=2))

    def is_completed(self) -> bool:
        """Check if experiment was previously completed."""
        return (self.checkpoint_dir / "COMPLETED").exists()

    def get_stats(self) -> Dict:
        """Get checkpoint statistics."""
        return {
            'experiment_id': self.experiment_id,
            'processed_users': len(self.processed_users),
            'total_predictions': self.total_predictions,
            'checkpoint_dir': str(self.checkpoint_dir),
            'is_completed': self.is_completed()
        }

    def _make_serializable(self, obj):
        """Convert numpy types to Python native types for JSON serialization."""
        import numpy as np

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

    @staticmethod
    def list_checkpoints(results_dir: Path) -> List[str]:
        """
        List all available checkpoints.

        Args:
            results_dir: Results directory

        Returns:
            List of experiment IDs with checkpoints
        """
        checkpoint_base = results_dir / "checkpoints"
        if not checkpoint_base.exists():
            return []

        checkpoints = []
        for exp_dir in checkpoint_base.iterdir():
            if exp_dir.is_dir():
                checkpoints.append(exp_dir.name)

        return sorted(checkpoints)

    @staticmethod
    def get_checkpoint_info(results_dir: Path, experiment_id: str) -> Optional[Dict]:
        """
        Get information about a specific checkpoint.

        Args:
            results_dir: Results directory
            experiment_id: Experiment ID

        Returns:
            Checkpoint information or None if not found
        """
        progress_file = results_dir / "checkpoints" / experiment_id / "progress.json"

        if not progress_file.exists():
            return None

        try:
            with open(progress_file, 'r') as f:
                data = json.load(f)
                return {
                    'experiment_id': experiment_id,
                    'total_predictions': data.get('total_predictions', 0),
                    'processed_users': len(data.get('processed_users', [])),
                    'last_updated': data.get('last_updated'),
                    'checkpoint_dir': str(progress_file.parent)
                }
        except Exception:
            return None


def find_or_create_experiment_id(results_dir: Path, model_name: str, dataset_name: str) -> str:
    """
    Find existing checkpoint or create new experiment ID.
    Prefers completed checkpoints (for analysis), then incomplete (for resuming),
    then creates new if neither exists.

    Args:
        results_dir: Results directory
        model_name: Name of the model
        dataset_name: Name of the dataset

    Returns:
        Experiment ID string (existing or new)
    """
    # Look for existing checkpoints matching this model and dataset
    checkpoint_base = results_dir / "checkpoints"
    if checkpoint_base.exists():
        prefix = f"{model_name}_{dataset_name}_"
        completed_checkpoints = []
        incomplete_checkpoints = []

        for exp_dir in checkpoint_base.iterdir():
            if exp_dir.is_dir() and exp_dir.name.startswith(prefix):
                completed_file = exp_dir / "COMPLETED"
                try:
                    timestamp = int(exp_dir.name.split('_')[-1])
                    if completed_file.exists():
                        completed_checkpoints.append((timestamp, exp_dir.name))
                    else:
                        incomplete_checkpoints.append((timestamp, exp_dir.name))
                except (ValueError, IndexError):
                    continue

        # Prefer completed checkpoints (for analysis)
        if completed_checkpoints:
            completed_checkpoints.sort(reverse=True)  # Newest first
            most_recent = completed_checkpoints[0][1]
            print(f"Found existing completed checkpoint: {most_recent}")
            return most_recent

        # If no completed, use incomplete (for resuming generation)
        if incomplete_checkpoints:
            incomplete_checkpoints.sort(reverse=True)
            most_recent = incomplete_checkpoints[0][1]
            print(f"Found existing incomplete checkpoint: {most_recent}")
            return most_recent

    # No checkpoint found, create new one
    timestamp = int(time.time())
    new_id = f"{model_name}_{dataset_name}_{timestamp}"
    print(f"Creating new checkpoint: {new_id}")
    return new_id


def generate_experiment_id(model_name: str, dataset_name: str) -> str:
    """
    Generate unique experiment ID.

    Args:
        model_name: Name of the model
        dataset_name: Name of the dataset

    Returns:
        Experiment ID string
    """
    timestamp = int(time.time())
    return f"{model_name}_{dataset_name}_{timestamp}"
