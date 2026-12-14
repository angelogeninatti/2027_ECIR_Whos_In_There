"""
Per-layer user-consistency profile, computed while an experiment runs.

For every user seen during a run this accumulates the activations of that
user's test items and measures how tightly each layer groups them: the paper's
user consistency C_u^(l), averaged over users into the profile S^(l). The
profile is stored in the run's results JSON, and run_layer_position.py reads it
back to locate the depth at which the user signal sits (paper RQ1).

Unlike src/user_model_analysis.py, which re-reads the saved activation files
afterwards for at most 200 users per experiment, this covers every user the run
processed.
"""

import numpy as np
from typing import Dict
from collections import defaultdict


class PreferenceAnalyzer:
    """Analyze user preference representations in LLM activations."""

    def __init__(self):
        self.user_activations = defaultdict(list)
        self.layer_names = None

    def add_user_item_activations(self, user_id: str, item_id: str,
                                  activations: Dict[str, np.ndarray]):
        """
        Store activations for a user-item pair.

        Args:
            user_id: User identifier
            item_id: Item identifier
            activations: Activation dictionary
        """
        if self.layer_names is None:
            self.layer_names = sorted(activations.keys(), key=lambda x: int(x.split('_')[1]))

        self.user_activations[user_id].append({
            'item_id': item_id,
            'activations': activations
        })

    def compute_preference_consistency(self, user_id: str) -> Dict[str, float]:
        """
        User consistency C_u^(l): the mean pairwise cosine similarity of this
        user's activations at each layer. A high score means the layer places
        that user's activations close together no matter which item is rated.

        Args:
            user_id: User identifier

        Returns:
            Dictionary mapping layer names to consistency scores (higher = more consistent)
        """
        if user_id not in self.user_activations:
            return {}

        user_items = self.user_activations[user_id]
        if len(user_items) < 2:
            return {}

        consistency_scores = {}

        for layer_name in self.layer_names:
            # Collect all activations for this layer across items
            layer_activations = []
            for item_data in user_items:
                act = item_data['activations'][layer_name]
                if len(act.shape) == 3:
                    act = act[0]
                layer_activations.append(act.flatten())

            # Compute pairwise similarities
            similarities = []
            for i in range(len(layer_activations)):
                for j in range(i + 1, len(layer_activations)):
                    cos_sim = np.dot(layer_activations[i], layer_activations[j]) / \
                             (np.linalg.norm(layer_activations[i]) *
                              np.linalg.norm(layer_activations[j]) + 1e-10)
                    similarities.append(cos_sim)

            # Mean similarity is the consistency score
            consistency_scores[layer_name] = float(np.mean(similarities)) if similarities else 0.0

        return consistency_scores

    def identify_preference_layers(self) -> Dict[str, Dict]:
        """
        Averages C_u^(l) over users into one value per layer, S^(l), and ranks
        the layers by it.

        Returns:
            Dictionary with layer-wise statistics and rankings
        """
        if self.layer_names is None or not self.user_activations:
            print("\nNo data available for layer analysis")
            return {}

        all_consistencies = defaultdict(list)

        # Compute consistency for all users
        for user_id in self.user_activations.keys():
            user_consistency = self.compute_preference_consistency(user_id)
            for layer_name, score in user_consistency.items():
                all_consistencies[layer_name].append(score)

        # Aggregate statistics per layer
        layer_statistics = {}
        for layer_name in self.layer_names:
            if layer_name in all_consistencies:
                scores = all_consistencies[layer_name]
                layer_statistics[layer_name] = {
                    'mean_consistency': float(np.mean(scores)),
                    'std_consistency': float(np.std(scores)),
                    'median_consistency': float(np.median(scores)),
                    'num_users': len(scores)
                }

        # Rank layers by mean consistency
        ranked_layers = sorted(
            layer_statistics.items(),
            key=lambda x: x[1]['mean_consistency'],
            reverse=True
        )

        print("\nUser consistency by layer")
        print("=" * 60)
        print(f"{'Layer':<15} {'Mean Consistency':<20} {'Std':<10}")
        print("-" * 60)
        for layer_name, stats in ranked_layers[:10]:  # Top 10
            print(f"{layer_name:<15} {stats['mean_consistency']:<20.4f} {stats['std_consistency']:<10.4f}")

        return {
            'layer_statistics': layer_statistics,
            'ranked_layers': [(name, stats) for name, stats in ranked_layers]
        }

    def generate_report(self) -> Dict:
        """
        Builds the section that src/main.py stores under 'preference_analysis'
        in the run's results JSON: one sample user's consistency scores, and the
        per-layer profile S^(l) over all users the run processed.

        run_layer_position.py reads the profile back out of this section; it
        accepts the older field name the reported runs were written with as
        well, so new and existing results files can be analyzed alike.

        Returns:
            Complete analysis report
        """
        print("\n" + "=" * 60)
        print("USER CONSISTENCY IN ACTIVATIONS")
        print("=" * 60)

        sample_user = list(self.user_activations.keys())[0] if self.user_activations else None
        if sample_user:
            sample_consistency = self.compute_preference_consistency(sample_user)
            print(f"Sample user ({sample_user}) consistency scores (first 5 layers):")
            for i, (layer, score) in enumerate(list(sample_consistency.items())[:5]):
                print(f"  {layer}: {score:.4f}")

        layer_analysis = self.identify_preference_layers()

        return {
            'sample_user_consistency': sample_consistency if sample_user else {},
            'layer_consistency_profile': layer_analysis,
        }
