"""
Robustness controls for the RQ1 consistency comparison.

The paper's RQ1 result compares user consistency C_u^(l) against item
consistency C_i^(l) with a one-sided Mann-Whitney U test on pairwise cosine
similarities (src/user_model_analysis.py). Four properties of that comparison
are not settled by the test itself, and this module measures each of them from
the same stored activations:

1. Mean vs. rank.  Delta = C_u - C_i is a difference of means while the test
   compares the two samples by rank, so the two can disagree in sign. Alongside
   Delta this module reports the common-language effect size
   CLES = U / (n_u * n_i) -- the probability that a randomly drawn same-user
   pair is more similar than a randomly drawn same-item pair -- and the
   difference of medians, both on the scale the test actually operates on.

2. Dependence between pairs.  Pairwise similarities are not independent: every
   activation enters many pairs. Two things are added. A set-level test treats
   each user and each item as one observation (its own consistency value), so
   the sample size is the number of users and items rather than the number of
   pairs. A permutation null over user identity reassigns activations to
   pseudo-users of the same set sizes and recomputes Delta, giving a reference
   distribution that carries the same dependence structure as the data.

3. Set size.  A user contributes one set of (up to) 10 activations, while an
   item contributes one activation per user who rated it, so the two sides are
   not measured over sets of the same size, and mean pairwise cosine depends on
   set size. The "matched" variant equalises the two set-size distributions by
   subsampling both sides.

4. Anisotropy.  Hidden states occupy a narrow cone whose shared direction
   varies with depth, which inflates raw cosine by a depth-dependent amount --
   directly relevant to the claim that the signal sits in early layers. The
   "centered" variant subtracts the layer's mean activation, computed over all
   users and items of that experiment, before computing cosine.

Each analysis is reported for the four variants raw/centered x all/matched, so
the effect of each control can be read off separately.
"""

from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

# Reuse the paper's Holm correction so the significance counts stay comparable.
from user_model_analysis import bonferroni_holm

VARIANTS = ("raw_all", "raw_matched", "centered_all", "centered_matched")


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------

def _load_npy_dict(path: Path) -> Dict[str, np.ndarray]:
    arr = np.load(path, allow_pickle=True)
    if isinstance(arr, np.ndarray) and arr.dtype == object:
        arr = arr.item()
    return arr


class ActivationMatrix:
    """
    The (user, item) activations of one experiment, addressed as a matrix.

    UserActivationStore (src/user_model_analysis.py) keeps every layer of every
    entry resident, which is what the paper's analyses need. The controls here
    need all entries of one layer at a time instead, over up to 1,000 users, so
    this class streams the activation files in chunks of layers sized to a
    memory budget: `iter_layer_chunks` yields a float32 array of shape
    (n_entries, chunk_layers, d) per pass. One pass is enough whenever the
    experiment fits in the budget, which is the common case.

    Users are taken in sorted order, as UserActivationStore does, so that a
    capped run covers the same users across models.
    """

    def __init__(self, activation_index: Dict[Tuple[str, str], Path],
                 predictions: Sequence[Dict], max_users: int = 1000):
        by_user: Dict[str, List[Dict]] = defaultdict(list)
        for pred in predictions:
            key = (str(pred['user_id']), str(pred['item_id']))
            if key in activation_index:
                by_user[str(pred['user_id'])].append(pred)

        eligible = sorted(u for u, items in by_user.items() if len(items) >= 2)
        kept_users = eligible[:max_users]

        self.paths: List[Path] = []
        self.user_of_entry: List[str] = []
        self.item_of_entry: List[str] = []
        self.true_rating: List[float] = []
        for user_id in kept_users:
            for pred in by_user[user_id]:
                item_id = str(pred['item_id'])
                self.paths.append(activation_index[(user_id, item_id)])
                self.user_of_entry.append(user_id)
                self.item_of_entry.append(item_id)
                rating = pred.get('true_rating')
                self.true_rating.append(float(rating) if rating is not None else np.nan)

        self.user_of_entry = np.asarray(self.user_of_entry)
        self.item_of_entry = np.asarray(self.item_of_entry)
        self.true_rating = np.asarray(self.true_rating, dtype=float)
        self.user_ids = kept_users

        if not self.paths:
            self.layer_names, self.dim = [], 0
            return
        probe = _load_npy_dict(self.paths[0])
        self.layer_names = sorted(probe.keys(), key=lambda name: int(name.split('_')[1]))
        self.dim = int(np.asarray(probe[self.layer_names[0]]).reshape(-1).shape[0])

    @property
    def n_entries(self) -> int:
        return len(self.paths)

    @property
    def n_layers(self) -> int:
        return len(self.layer_names)

    def groups(self, labels: np.ndarray, min_size: int = 2) -> Dict[str, np.ndarray]:
        """Entry indices grouped by `labels`, keeping groups of at least `min_size`."""
        out: Dict[str, List[int]] = defaultdict(list)
        for i, label in enumerate(labels):
            out[label].append(i)
        return {label: np.asarray(idx) for label, idx in out.items() if len(idx) >= min_size}

    def layer_vectors(self, layer_index: int) -> np.ndarray:
        """
        One layer of every entry, shape (n_entries, d). Used by the probe
        controls, which only ever need the single layer the paper probes.
        """
        name = self.layer_names[layer_index]
        out = np.empty((self.n_entries, self.dim), dtype=np.float32)
        for row, path in enumerate(self.paths):
            out[row] = np.asarray(_load_npy_dict(path)[name]).reshape(-1)
        return out

    def iter_layer_chunks(self, budget_bytes: int = 3 * 1024 ** 3
                          ) -> Iterator[Tuple[List[int], np.ndarray]]:
        """
        Yields (layer indices, activations) with activations of shape
        (n_entries, len(layer indices), d), float32.
        """
        if not self.paths:
            return
        per_layer = self.n_entries * self.dim * 4
        chunk = max(1, min(self.n_layers, int(budget_bytes // max(per_layer, 1))))
        for start in range(0, self.n_layers, chunk):
            layer_idx = list(range(start, min(start + chunk, self.n_layers)))
            names = [self.layer_names[i] for i in layer_idx]
            block = np.empty((self.n_entries, len(names), self.dim), dtype=np.float32)
            for row, path in enumerate(self.paths):
                act = _load_npy_dict(path)
                for col, name in enumerate(names):
                    block[row, col] = np.asarray(act[name]).reshape(-1)
            yield layer_idx, block


# --------------------------------------------------------------------------
# Pair bookkeeping
# --------------------------------------------------------------------------

def _pairs_within(groups: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    All within-group index pairs, plus the group each pair belongs to (as a
    position into sorted(groups)), which the set-level test aggregates over.
    """
    left, right, owner = [], [], []
    for g, label in enumerate(sorted(groups)):
        idx = groups[label]
        for a, b in combinations(range(len(idx)), 2):
            left.append(idx[a])
            right.append(idx[b])
            owner.append(g)
    return (np.asarray(left, dtype=np.int64), np.asarray(right, dtype=np.int64),
            np.asarray(owner, dtype=np.int64))


def matched_groups(user_groups: Dict[str, np.ndarray], item_groups: Dict[str, np.ndarray],
                   cap: int = 10, seed: int = 42
                   ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """
    Subsamples both sides so that the two set-size distributions are identical.

    Each item set is first capped at `cap` activations (the most a user can
    contribute). Every capped item set of size s is then paired with one
    randomly chosen user set of the same size s, drawn from the users with at
    least s activations, so the same multiset of sizes appears on both sides.
    Users are drawn without replacement while the pool lasts, which keeps the
    matched user sample as close as possible to an even coverage of users.
    """
    rng = np.random.default_rng(seed)

    matched_items: Dict[str, np.ndarray] = {}
    for label, idx in item_groups.items():
        take = idx if len(idx) <= cap else rng.choice(idx, size=cap, replace=False)
        matched_items[label] = np.sort(take)

    by_capacity: Dict[int, List[str]] = defaultdict(list)
    for label, idx in user_groups.items():
        by_capacity[len(idx)].append(label)
    for labels in by_capacity.values():
        rng.shuffle(labels)

    capacities = sorted(by_capacity)
    pools = {s: [label for cap_size in capacities if cap_size >= s
                 for label in by_capacity[cap_size]] for s in set(
        len(v) for v in matched_items.values())}
    for pool in pools.values():
        rng.shuffle(pool)
    cursor = {s: 0 for s in pools}

    matched_users: Dict[str, np.ndarray] = {}
    for n_taken, (label, idx) in enumerate(sorted(matched_items.items())):
        size = len(idx)
        pool = pools.get(size, [])
        if not pool:
            continue
        user_label = pool[cursor[size] % len(pool)]
        cursor[size] += 1
        source = user_groups[user_label]
        take = source if len(source) == size else rng.choice(source, size=size, replace=False)
        matched_users[f'{user_label}#{n_taken}'] = np.sort(take)

    return matched_users, matched_items


# --------------------------------------------------------------------------
# Per-layer comparison
# --------------------------------------------------------------------------

def _normalize(block: np.ndarray, center: bool) -> np.ndarray:
    v = block.astype(np.float32, copy=True)
    if center:
        v -= v.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    np.maximum(norms, 1e-10, out=norms)
    return v / norms


def compare_layer(vectors: np.ndarray, user_pairs, item_pairs, center: bool) -> Dict[str, float]:
    """
    One layer's user-vs-item consistency comparison, reported as a difference of
    means (Delta, the paper's user signal), a difference of medians, and the
    common-language effect size of the one-sided Mann-Whitney U test, which puts
    the magnitude on the scale the test operates on.
    """
    v = _normalize(vectors, center)
    u_left, u_right, _ = user_pairs
    i_left, i_right, _ = item_pairs

    if len(u_left) == 0 or len(i_left) == 0:
        return {}

    sim_u = np.einsum('ij,ij->i', v[u_left], v[u_right])
    sim_i = np.einsum('ij,ij->i', v[i_left], v[i_right])

    stat, p_pair = stats.mannwhitneyu(sim_u, sim_i, alternative='greater')
    cles = float(stat) / (len(sim_u) * len(sim_i))

    return {
        'c_u': float(np.mean(sim_u)),
        'c_i': float(np.mean(sim_i)),
        'delta': float(np.mean(sim_u) - np.mean(sim_i)),
        'median_diff': float(np.median(sim_u) - np.median(sim_i)),
        'cles': cles,
        'p_pair': float(p_pair),
        'n_user_pairs': int(len(sim_u)),
        'n_item_pairs': int(len(sim_i)),
    }


def holm_over_layers(rows: List[Dict], p_key: str, adj_key: str) -> None:
    """Applies the paper's Holm correction across the layers of one experiment, in place."""
    adjusted = bonferroni_holm([r.get(p_key, float('nan')) for r in rows])
    for row, value in zip(rows, adjusted):
        row[adj_key] = float(value)


# --------------------------------------------------------------------------
# Permutation null over user identity
# --------------------------------------------------------------------------

def permutation_null_layer(vectors: np.ndarray, user_groups: Dict[str, np.ndarray],
                           item_pairs, center: bool, item_codes: np.ndarray,
                           n_perm: int = 1000, seed: int = 42) -> Dict[str, float]:
    """
    Delta at one layer against a null in which user identity carries no
    information.

    Each permutation reassigns the experiment's activations to pseudo-users
    whose set sizes are exactly the real ones, then recomputes C_u over those
    pseudo-users; item consistency is untouched, since only the user labels are
    shuffled. Pairs that happen to fall on the same item are dropped from a
    pseudo-user's set, because a real user's activations are always for
    distinct items. The observed Delta is then located in that null
    distribution.

    The similarities of all entry pairs are precomputed once as a Gram matrix,
    so a permutation costs only indexing. That matrix is quadratic in the
    number of entries, which is why callers pass a subsample of users here
    rather than the full set.
    """
    v = _normalize(vectors, center)
    gram = v @ v.T

    i_left, i_right, _ = item_pairs
    c_i = float(np.mean(gram[i_left, i_right]))

    entries = np.concatenate([idx for idx in user_groups.values()])
    sizes = np.array([len(idx) for idx in user_groups.values()])
    bounds = np.concatenate([[0], np.cumsum(sizes)])

    # Positions (into the concatenated array) of every within-group pair. These
    # depend only on the group sizes, so they are the same for every
    # permutation and the shuffled entry ids can simply be indexed with them.
    pos_left, pos_right = [], []
    for start, end in zip(bounds[:-1], bounds[1:]):
        block = np.arange(start, end)
        a, b = np.triu_indices(len(block), k=1)
        pos_left.append(block[a])
        pos_right.append(block[b])
    pos_left = np.concatenate(pos_left)
    pos_right = np.concatenate(pos_right)

    obs_left, obs_right = entries[pos_left], entries[pos_right]
    c_u = float(np.mean(gram[obs_left, obs_right]))
    delta_obs = c_u - c_i

    rng = np.random.default_rng(seed)
    null = np.empty(n_perm, dtype=np.float64)
    for b in range(n_perm):
        shuffled = rng.permutation(entries)
        left, right = shuffled[pos_left], shuffled[pos_right]
        keep = item_codes[left] != item_codes[right]
        null[b] = gram[left[keep], right[keep]].mean() - c_i

    # One-sided: how often an uninformative grouping reaches the observed Delta.
    p_value = (1.0 + np.sum(null >= delta_obs)) / (n_perm + 1.0)
    sd = float(np.std(null))
    return {
        'delta_observed': float(delta_obs),
        'c_u_observed': c_u,
        'c_i_observed': c_i,
        'null_mean': float(np.mean(null)),
        'null_sd': sd,
        'null_q99': float(np.quantile(null, 0.99)),
        'perm_p': float(p_value),
        'perm_z': float((delta_obs - np.mean(null)) / sd) if sd > 0 else float('nan'),
        'n_perm': int(n_perm),
    }


def drop_same_item_pairs(pairs: Tuple[np.ndarray, np.ndarray, np.ndarray],
                         item_of_entry: np.ndarray):
    """Removes pairs whose two activations are for the same item."""
    left, right, owner = pairs
    keep = item_of_entry[left] != item_of_entry[right]
    return left[keep], right[keep], owner[keep]
