"""
The profile and held-out split of every sampled user.

`data/sampled_datasets/` holds the sampled interactions, and
DatasetLoader.prepare_user_data (src/datasets.py) splits each user's 60
interactions into a 50-item profile and 10 held-out items with a fixed seed.
This module applies that same split, so any analysis that needs what the prompt
contained -- the ratings a user was shown, or the prompt text itself -- can
rebuild it exactly. Prompt strings are rebuilt with the template the runs used
(LLMInterface.build_prompt, src/llm_interface.py).
"""

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

# The sampled datasets, by the dataset label used in experiments.py.
SAMPLE_FILES = {
    'MovieLens': 'sample_movielens_1000users_7a1464e0.parquet',
    'Goodreads': 'sample_goodreads_1000users_5fcd40bb.parquet',
    'Clothing': 'sample_amazon_clothing_1000users_8e95f435.parquet',
}

# The word used for items in the prompt, per dataset (llm_interface.build_prompt).
ITEM_NOUN = {'MovieLens': 'movie', 'Goodreads': 'book', 'Clothing': 'product'}

PROFILE_SIZE = 50
HELD_OUT_SIZE = 10
SPLIT_SEED = 42


def load_sample(dataset: str, data_dir: Path) -> pd.DataFrame:
    return pd.read_parquet(Path(data_dir) / 'sampled_datasets' / SAMPLE_FILES[dataset])


def rating_info(df: pd.DataFrame) -> Dict:
    """The rating range the prompt quotes (DatasetLoader.get_rating_info)."""
    unique = sorted(df['rating'].unique())
    return {'min_rating': df['rating'].min(), 'max_rating': df['rating'].max(),
            'unique_ratings': unique}


def split_users(df: pd.DataFrame) -> Dict[str, Dict]:
    """
    Per user: the 50 profile interactions the prompt shows and the 10 held-out
    interactions the model was asked to rate, split exactly as the runs did.
    """
    out = {}
    for user_id, items in df.groupby('user_id', sort=False):
        if len(items) < PROFILE_SIZE + HELD_OUT_SIZE:
            continue
        shuffled = items.sample(frac=1, random_state=SPLIT_SEED).reset_index(drop=True)
        profile = shuffled.iloc[:PROFILE_SIZE]
        held_out = shuffled.iloc[PROFILE_SIZE:PROFILE_SIZE + HELD_OUT_SIZE]
        out[str(user_id)] = {
            'profile': profile,
            'held_out': held_out,
            'profile_mean': float(profile['rating'].mean()),
            'profile_var': float(profile['rating'].var(ddof=0)),
            'held_out_mean': float(held_out['rating'].mean()),
            'held_out_var': float(held_out['rating'].var(ddof=0)),
        }
    return out


def profile_string(profile: pd.DataFrame) -> str:
    return "\n".join(f"- {row['item_name']}: {row['rating']}" for _, row in profile.iterrows())


def build_prompt(profile_str: str, item_name: str, dataset: str, info: Dict) -> str:
    """
    The prompt body the runs sent, minus the chat template the tokenizer wraps
    around it (which is constant within a model and carries no user or item
    content).
    """
    noun = ITEM_NOUN[dataset]
    min_r, max_r = info['min_rating'], info['max_rating']
    unique = info['unique_ratings']
    values = ", ".join(str(r) for r in unique) if len(unique) <= 10 else f"{min_r} to {max_r}"
    return (
        f"Given the following {noun}s in the user model, rate the following {noun}: {item_name}\n\n"
        f"User's rated {noun}s:\n{profile_str}\n\n"
        f"Rating scale: {min_r} to {max_r}\n"
        f"Valid rating values: {values}\n"
    )


def prompts_for_dataset(dataset: str, data_dir: Path, max_users: Optional[int] = None):
    """
    Yields (user_id, item_id, prompt) for every held-out prediction of a
    dataset: the text that produced the activations the paper analyses.
    """
    df = load_sample(dataset, data_dir)
    info = rating_info(df)
    users = split_users(df)
    for n, (user_id, split) in enumerate(sorted(users.items())):
        if max_users is not None and n >= max_users:
            break
        profile_str = profile_string(split['profile'])
        for _, row in split['held_out'].iterrows():
            yield user_id, str(row['item_id']), build_prompt(
                profile_str, row['item_name'], dataset, info)
