"""
Metrics for analyzing layer activations.
Computes mean, variance, entropy, and other statistics.
"""

import numpy as np
from typing import Dict, List
from scipy.stats import entropy as scipy_entropy, skew, kurtosis


class ActivationMetrics:
    """Compute metrics on layer activations."""

    @staticmethod
    def compute_layer_metrics(activation: np.ndarray) -> Dict[str, float]:
        """
        Compute metrics for a single layer's activation.

        Args:
            activation: Activation tensor of shape (batch, seq_len, hidden_dim)

        Returns:
            Dictionary of metrics
        """
        # Average over sequence length to get (batch, hidden_dim)
        # Then take first batch element
        if len(activation.shape) == 3:
            activation = activation[0]  # (seq_len, hidden_dim)

        # Compute statistics across the sequence dimension
        metrics = {
            'mean': float(np.mean(activation)),
            'std': float(np.std(activation)),
            'var': float(np.var(activation)),
            'min': float(np.min(activation)),
            'max': float(np.max(activation)),
            'median': float(np.median(activation)),

            # Per-neuron statistics aggregated
            'mean_of_means': float(np.mean(np.mean(activation, axis=0))),
            'mean_of_vars': float(np.mean(np.var(activation, axis=0))),
            'var_of_means': float(np.var(np.mean(activation, axis=0))),

            # Sparsity
            'sparsity': float(np.mean(activation == 0)),
            'active_ratio': float(np.mean(activation > 0)),

            # Entropy (approximate using histogram)
            'entropy': ActivationMetrics._compute_entropy(activation),

            # L2 norm
            'l2_norm': float(np.linalg.norm(activation)),
            'mean_l2_norm': float(np.mean(np.linalg.norm(activation, axis=1))),
        }

        return metrics

    @staticmethod
    def _compute_entropy(activation: np.ndarray, bins: int = 50) -> float:
        """Compute entropy of activation distribution."""
        flat = activation.flatten()
        hist, _ = np.histogram(flat, bins=bins, density=True)
        hist = hist + 1e-10  # Avoid log(0)
        hist = hist / hist.sum()  # Normalize
        return float(scipy_entropy(hist))

    @staticmethod
    def compute_all_layers_metrics(activations: Dict[str, np.ndarray]) -> Dict[str, Dict[str, float]]:
        """
        Compute metrics for all layers.

        Args:
            activations: Dictionary mapping layer names to activation arrays

        Returns:
            Dictionary mapping layer names to their metrics
        """
        all_metrics = {}

        for layer_name, activation in activations.items():
            all_metrics[layer_name] = ActivationMetrics.compute_layer_metrics(activation)

        return all_metrics

    @staticmethod
    def compute_inter_layer_metrics(activations: Dict[str, np.ndarray]) -> Dict[str, float]:
        """
        Compute metrics across layers (inter-layer analysis).

        Args:
            activations: Dictionary mapping layer names to activation arrays

        Returns:
            Dictionary of inter-layer metrics
        """
        layer_names = sorted(activations.keys(), key=lambda x: int(x.split('_')[1]))
        layer_means = []
        layer_vars = []
        layer_norms = []

        for layer_name in layer_names:
            activation = activations[layer_name]
            if len(activation.shape) == 3:
                activation = activation[0]

            layer_means.append(np.mean(activation))
            layer_vars.append(np.var(activation))
            layer_norms.append(np.linalg.norm(activation))

        inter_metrics = {
            'mean_across_layers': float(np.mean(layer_means)),
            'var_across_layers': float(np.var(layer_means)),
            'std_across_layers': float(np.std(layer_means)),

            'mean_var_across_layers': float(np.mean(layer_vars)),
            'var_of_vars_across_layers': float(np.var(layer_vars)),

            'mean_norm_across_layers': float(np.mean(layer_norms)),
            'var_norm_across_layers': float(np.var(layer_norms)),

            # Trend analysis
            'mean_trend': float(np.polyfit(range(len(layer_means)), layer_means, 1)[0]),
            'var_trend': float(np.polyfit(range(len(layer_vars)), layer_vars, 1)[0]),
            'norm_trend': float(np.polyfit(range(len(layer_norms)), layer_norms, 1)[0]),
        }

        return inter_metrics

    @staticmethod
    def flatten_metrics(layer_metrics: Dict[str, Dict[str, float]],
                       inter_metrics: Dict[str, float]) -> np.ndarray:
        """
        Flatten all metrics into a single feature vector for ML.

        Args:
            layer_metrics: Per-layer metrics
            inter_metrics: Inter-layer metrics

        Returns:
            Flattened numpy array of all metrics
        """
        features = []

        # Add inter-layer metrics first
        for value in inter_metrics.values():
            features.append(value)

        # Add per-layer metrics
        layer_names = sorted(layer_metrics.keys(), key=lambda x: int(x.split('_')[1]))
        for layer_name in layer_names:
            for value in layer_metrics[layer_name].values():
                features.append(value)

        return np.array(features)

    @staticmethod
    def flatten_metrics_model_agnostic(layer_metrics: Dict[str, Dict[str, float]],
                                       inter_metrics: Dict[str, float]) -> np.ndarray:
        """
        Flatten metrics into a fixed-size feature vector that works across different model architectures.
        Uses inter-layer metrics and aggregate statistics from layer metrics.

        Args:
            layer_metrics: Per-layer metrics
            inter_metrics: Inter-layer metrics

        Returns:
            Fixed-size numpy array of model-agnostic metrics
        """
        features = []

        # Add inter-layer metrics (these are already model-agnostic)
        for value in inter_metrics.values():
            features.append(value)

        # Compute aggregate statistics across all layers for each metric type
        if layer_metrics:
            # Get all metric names from the first layer
            metric_names = list(next(iter(layer_metrics.values())).keys())

            for metric_name in metric_names:
                # Collect values for this metric across all layers
                values = [layer_metrics[layer][metric_name] for layer in layer_metrics]
                n = len(values)

                # Early (first 25%) vs late (last 25%) layer comparison
                quarter = max(1, n // 4)
                early_mean = float(np.mean(values[:quarter]))
                late_mean = float(np.mean(values[-quarter:]))
                # Ratio: how much does this metric grow/shrink from early to late layers?
                late_early_ratio = late_mean / (early_mean + 1e-10)

                # Add aggregate statistics (5 original + 3 new = 8 per metric)
                features.extend([
                    float(np.mean(values)),          # mean across layers
                    float(np.std(values)),            # std across layers
                    float(np.min(values)),            # min across layers
                    float(np.max(values)),            # max across layers
                    float(np.median(values)),         # median across layers
                    float(skew(values)) if n > 2 else 0.0,      # skewness
                    float(kurtosis(values)) if n > 3 else 0.0,  # excess kurtosis
                    late_early_ratio,                 # late-layer / early-layer ratio
                ])

        return np.array(features)


    @staticmethod
    def compute_raw_activation_features(activations: Dict[str, np.ndarray]) -> np.ndarray:
        """
        Compute richer features directly from raw activation arrays.
        These supplement the summary statistics already stored in layer_metrics with:
          - Inter-layer cosine similarities (representational drift across depth)
          - Per-layer skewness and kurtosis (shape of the 4096-d distribution)

        Args:
            activations: Dict of layer_name -> array of shape (1, 1, hidden_dim)

        Returns:
            1-D feature vector (~13 values)
        """
        layer_names = sorted(activations.keys(), key=lambda x: int(x.split('_')[1]))

        # Flatten each layer's activation to a 1-D vector
        vectors = [activations[ln].reshape(-1).astype(np.float32) for ln in layer_names]
        n = len(vectors)
        q = max(1, n // 4)

        # --- Inter-layer cosine similarities (consecutive pairs) ---
        cos_sims = []
        for i in range(n - 1):
            v1, v2 = vectors[i], vectors[i + 1]
            denom = np.linalg.norm(v1) * np.linalg.norm(v2)
            cos_sims.append(float(np.dot(v1, v2) / (denom + 1e-10)))

        features = [
            float(np.mean(cos_sims)),          # avg layer-to-layer similarity
            float(np.std(cos_sims)),            # variability in similarity
            float(np.min(cos_sims)),            # biggest single representation shift
            float(np.mean(cos_sims[:len(cos_sims) // 2])),  # early-layer avg similarity
            float(np.mean(cos_sims[len(cos_sims) // 2:])),  # late-layer avg similarity
        ] if cos_sims else [0.0] * 5

        # --- Per-layer skewness and kurtosis of the hidden-state distribution ---
        layer_skews = [float(skew(v)) for v in vectors]
        layer_kurts = [float(kurtosis(v)) for v in vectors]  # excess kurtosis

        features += [
            float(np.mean(layer_skews)),        # avg skewness across all layers
            float(np.std(layer_skews)),          # variability in skewness
            float(np.mean(layer_skews[:q])),     # early-layer skewness
            float(np.mean(layer_skews[-q:])),    # late-layer skewness
            float(np.mean(layer_kurts)),         # avg kurtosis across all layers
            float(np.std(layer_kurts)),          # variability in kurtosis
            float(np.mean(layer_kurts[:q])),     # early-layer kurtosis
            float(np.mean(layer_kurts[-q:])),    # late-layer kurtosis
        ]

        return np.array(features, dtype=np.float32)


def compute_activation_similarity(activations1: Dict[str, np.ndarray],
                                  activations2: Dict[str, np.ndarray]) -> Dict[str, float]:
    """
    Compute similarity between two activation dictionaries (for preference analysis).

    Args:
        activations1: First activation dictionary
        activations2: Second activation dictionary

    Returns:
        Dictionary mapping layer names to cosine similarity
    """
    similarities = {}

    for layer_name in activations1.keys():
        if layer_name not in activations2:
            continue

        act1 = activations1[layer_name]
        act2 = activations2[layer_name]

        if len(act1.shape) == 3:
            act1 = act1[0]
        if len(act2.shape) == 3:
            act2 = act2[0]

        # Flatten and compute cosine similarity
        flat1 = act1.flatten()
        flat2 = act2.flatten()

        cos_sim = np.dot(flat1, flat2) / (np.linalg.norm(flat1) * np.linalg.norm(flat2) + 1e-10)
        similarities[layer_name] = float(cos_sim)

    return similarities


def compute_activation_distance(activations1: Dict[str, np.ndarray],
                                activations2: Dict[str, np.ndarray]) -> Dict[str, float]:
    """
    Compute Euclidean distance between two activation dictionaries.

    Args:
        activations1: First activation dictionary
        activations2: Second activation dictionary

    Returns:
        Dictionary mapping layer names to distances
    """
    distances = {}

    for layer_name in activations1.keys():
        if layer_name not in activations2:
            continue

        act1 = activations1[layer_name]
        act2 = activations2[layer_name]

        if len(act1.shape) == 3:
            act1 = act1[0]
        if len(act2.shape) == 3:
            act2 = act2[0]

        # Flatten and compute distance
        flat1 = act1.flatten()
        flat2 = act2.flatten()

        distance = float(np.linalg.norm(flat1 - flat2))
        distances[layer_name] = distance

    return distances
