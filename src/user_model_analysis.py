"""
The analyses behind the paper's RQ1 and RQ2 results.

These build on the per-(user, item) activation .npy files extracted by the main
experiments (src/main.py) -- no new LLM inference is required. They rely on
ExperimentRunner._build_activation_index (src/main.py) to locate activation
files, which handles the alphanumeric user/item IDs used by Amazon Clothing and
Goodreads as well as MovieLens' integer ones.

Three analyses are provided:

1. item_confound_control       - RQ1, "A user signal is detectable": are
                                  same-user activation pairs more similar than
                                  pairs of different users who rated the same
                                  item? Yields the paper's Delta and the
                                  percentage of significant layers.
2. preference_vector_decoding  - RQ2, "The user signal carries how a user
                                  rates": can a linear probe read a user's
                                  average rating and rating variance out of
                                  their preference vector?
3. layer_position_stats        - RQ1, "The user signal sits in early layers":
                                  at which depth does user consistency peak,
                                  and is an early peak just an artifact of
                                  consistency fading with depth?
"""

from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score


def bonferroni_holm(pvals: List[float]) -> np.ndarray:
    """Holm-Bonferroni step-down adjusted p-values (NaNs pass through as NaN)."""
    pvals = np.asarray(pvals, dtype=float)
    adj = np.full_like(pvals, np.nan)
    valid = ~np.isnan(pvals)
    if not valid.any():
        return adj
    idx = np.where(valid)[0]
    v = pvals[idx]
    m = len(v)
    order = np.argsort(v)
    tmp = np.empty(m)
    for rank, k in enumerate(order):
        tmp[k] = min(v[k] * (m - rank), 1.0)
    for i in range(1, m):
        tmp[order[i]] = max(tmp[order[i]], tmp[order[i - 1]])
    adj[idx] = tmp
    return adj


def _load_npy_dict(path: Path) -> Dict[str, np.ndarray]:
    arr = np.load(path, allow_pickle=True)
    if isinstance(arr, np.ndarray) and arr.dtype == object:
        arr = arr.item()
    return arr


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / (denom + 1e-10))


class UserActivationStore:
    """
    Loads and caches per-(user, item) layer activation vectors for one
    experiment, capped to at most max_users of them (1000 for every analysis
    reported in the paper, i.e. every user the sampling protocol provides).
    Users are taken in sorted user_id order rather than randomly, so that a
    given experiment always yields the same sample and, since the same corpus
    is sampled with the same fixed seed across models, different models'
    stores tend to cover the same users.
    """

    def __init__(self, activation_index: Dict[Tuple[str, str], Path],
                 predictions: List[Dict], max_users: int = 1000):
        by_user: Dict[str, List[Dict]] = defaultdict(list)
        for pred in predictions:
            key = (str(pred['user_id']), str(pred['item_id']))
            if key in activation_index:
                by_user[str(pred['user_id'])].append(pred)

        # Only users with >=2 activated items are usable for within-user similarity.
        eligible_users = sorted(u for u, items in by_user.items() if len(items) >= 2)
        self.user_ids = eligible_users[:max_users]

        self.layer_names: Optional[List[str]] = None
        self.data: Dict[str, List[Dict]] = {}
        self.by_item: Dict[str, List[Dict]] = defaultdict(list)

        for user_id in self.user_ids:
            entries = []
            for pred in by_user[user_id]:
                key = (user_id, str(pred['item_id']))
                path = activation_index[key]
                try:
                    act = _load_npy_dict(path)
                except Exception:
                    continue
                if self.layer_names is None:
                    self.layer_names = sorted(act.keys(), key=lambda x: int(x.split('_')[1]))
                vectors = {ln: act[ln].reshape(-1).astype(np.float32) for ln in self.layer_names}
                entry = {
                    'item_id': str(pred['item_id']),
                    'true_rating': float(pred['true_rating']) if pred.get('true_rating') is not None else np.nan,
                    'vectors': vectors,
                }
                entries.append(entry)
                self.by_item[entry['item_id']].append({'user_id': user_id, 'vectors': vectors})
            if len(entries) >= 2:
                self.data[user_id] = entries

        self.user_ids = list(self.data.keys())

    def preference_vector(self, user_id: str, layer_name: str) -> np.ndarray:
        return np.mean([e['vectors'][layer_name] for e in self.data[user_id]], axis=0)


# --------------------------------------------------------------------------
# 1. Item-confound control
# --------------------------------------------------------------------------

def item_confound_control(store: UserActivationStore) -> Dict[str, Dict]:
    """
    RQ1's test that a user signal is present, run layer by layer.

    At each layer it compares two pairwise cosine-similarity distributions:
      - within_user:             same user, different items (same-user pairs)
      - between_user_same_item:  different users, SAME item (item-controlled
                                 pairs, the baseline)

    Holding the item fixed in the baseline means item content cannot explain any
    advantage the same-user pairs have over it, so that advantage is the user
    signal. Its size at a layer is the difference between the two means (the
    paper's Delta); its reliability is a one-sided Mann-Whitney U test, which
    makes no normality assumption, Bonferroni-Holm corrected across the layers
    of the experiment and reported at p<0.01.
    """
    results = {}

    for layer_name in store.layer_names:
        within, between_same = [], []

        for user_id, entries in store.data.items():
            vecs = [e['vectors'][layer_name] for e in entries]
            for i, j in combinations(range(len(vecs)), 2):
                within.append(_cosine(vecs[i], vecs[j]))

        for item_id, raters in store.by_item.items():
            if len(raters) < 2:
                continue
            vecs = [r['vectors'][layer_name] for r in raters]
            for i, j in combinations(range(len(vecs)), 2):
                between_same.append(_cosine(vecs[i], vecs[j]))

        entry = {
            'within_user_mean': float(np.mean(within)) if within else float('nan'),
            'between_user_same_item_mean': float(np.mean(between_same)) if between_same else float('nan'),
            'n_within': len(within),
            'n_between_same_item': len(between_same),
        }

        if within and between_same:
            u_stat, p_value = stats.mannwhitneyu(within, between_same, alternative='greater')
            entry['within_gt_same_item_p'] = float(p_value)
        else:
            entry['within_gt_same_item_p'] = float('nan')

        results[layer_name] = entry

    # Bonferroni-Holm correction across the family of per-layer tests within
    # this experiment (one model x corpus run), as reported in the paper.
    layer_order = list(results.keys())
    raw = [results[ln]['within_gt_same_item_p'] for ln in layer_order]
    for ln, adjusted in zip(layer_order, bonferroni_holm(raw)):
        results[ln]['within_gt_same_item_p_holm'] = float(adjusted)

    return results


# --------------------------------------------------------------------------
# 2. Preference-vector decoding
# --------------------------------------------------------------------------

def preference_vector_decoding(store: UserActivationStore, layer_name: str,
                                n_splits: int = 5, seed: int = 42) -> Dict[str, float]:
    """
    RQ2's linear probe. The user's per-item activations at `layer_name` are
    averaged into one vector (their preference vector), and a ridge regression
    is fitted to read three properties of that user out of it:
      - mean_true_rating: average rating over the user's held-out test items,
                          i.e. whether they rate generously or harshly
      - rating_variance:  variance of those ratings, i.e. whether they use the
                          whole scale or stay close to a single value
      - n_items:          how many test items the user has (10 minus their
                          unparseable answers) -- the control target. Its value
                          appears neither in the prompt nor in the ratings, but
                          it is the number of activations averaged into the
                          preference vector and depends on how often the model
                          fails on that user's prompts, so its R^2 is a
                          conservative baseline for the other two (online
                          appendix A.9).

    Neither of the first two targets appears in the prompt: the test items are
    held out of the profile the model is shown. R^2 is out-of-sample (5-fold
    cross-validation), so R^2 > 0 means the preference vector predicts the
    target better than the training-set mean does.
    """
    user_ids = [u for u in store.user_ids if len(store.data[u]) >= 2]
    if len(user_ids) < n_splits * 2:
        return {}

    X = np.stack([store.preference_vector(u, layer_name) for u in user_ids])

    targets = {
        'mean_true_rating': np.array([np.nanmean([e['true_rating'] for e in store.data[u]]) for u in user_ids]),
        'rating_variance': np.array([np.nanvar([e['true_rating'] for e in store.data[u]]) for u in user_ids]),
        'n_items': np.array([len(store.data[u]) for u in user_ids], dtype=float),
    }

    results = {}
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for target_name, y in targets.items():
        if np.isnan(y).any() or np.std(y) < 1e-8:
            results[f'{target_name}_r2'] = float('nan')
            continue
        preds = np.zeros_like(y)
        for train_idx, test_idx in kf.split(X):
            model = Ridge(alpha=10.0)
            model.fit(X[train_idx], y[train_idx])
            preds[test_idx] = model.predict(X[test_idx])
        results[f'{target_name}_r2'] = float(r2_score(y, preds))

    return results


# --------------------------------------------------------------------------

def layer_position_stats(layer_consistency, top_k: int = 10) -> Dict:
    """
    Summarizes one S^(l) profile: where its top_k layers sit, whether it simply
    declines with depth, and how peaked it is.

    Kept separate from layer_position_profile so the same summary can be applied
    to profiles that were computed elsewhere -- in particular the ones each run
    stored in its results JSON while the experiment was running (see
    src/preference_analysis.py), which cover every processed user rather than the
    capped sample a re-analysis loads. run_layer_position.py reads those, and
    they are the source of the paper's RQ1 depth numbers.
    """
    layer_consistency = np.asarray(layer_consistency, dtype=float)
    n_layers = len(layer_consistency)
    top = np.argsort(-layer_consistency)[:min(top_k, n_layers)]
    first_third, last_third = n_layers // 3, 2 * n_layers // 3

    if n_layers > 2:
        r, p_value = stats.pearsonr(np.arange(n_layers), layer_consistency)
    else:
        r, p_value = float('nan'), float('nan')

    return {
        'n_layers': n_layers,
        'top_k': int(len(top)),
        'top_k_in_first_third': int(np.sum(top < first_third)),
        'top_k_in_middle_third': int(np.sum((top >= first_third) & (top < last_third))),
        'top_k_in_last_third': int(np.sum(top >= last_third)),
        'top_layer': int(np.argmax(layer_consistency)),
        'depth_pearson_r': float(r),
        'depth_pearson_p': float(p_value),
        'layer_consistency_variance': float(np.var(layer_consistency)),
        'layer_consistency': ';'.join(f'{v:.6f}' for v in layer_consistency),
    }
