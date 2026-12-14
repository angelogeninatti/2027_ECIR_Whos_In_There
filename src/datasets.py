"""
Dataset loaders for recommendation datasets.
Supports: Movielens, Amazon Review Data, Goodreads
"""

import pandas as pd
import json
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np


class DatasetLoader:
    """Base class for dataset loaders."""

    def __init__(self, path: str):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"Dataset not found at {path}")

    def load(self) -> pd.DataFrame:
        """Load dataset and return DataFrame with columns: user_id, item_id, rating, item_name"""
        raise NotImplementedError

    def get_rating_info(self, df: pd.DataFrame) -> Dict:
        """Get rating range information from the dataset."""
        min_rating = df['rating'].min()
        max_rating = df['rating'].max()
        unique_ratings = sorted(df['rating'].unique())
        return {
            'min_rating': min_rating,
            'max_rating': max_rating,
            'unique_ratings': unique_ratings,
            'rating_range': max_rating - min_rating
        }

    def prepare_user_data(self, df: pd.DataFrame, user_id: str,
                         train_size: int, max_test_items: int,
                         random_state: int = 42) -> Tuple[List[Dict], List[Dict]]:
        """
        Split user's items into training (user model) and test set.

        Returns:
            user_model: List of {item_id, item_name, rating} for user profile
            test_items: List of {item_id, item_name, rating} for testing
        """
        user_items = df[df['user_id'] == user_id].copy()

        if len(user_items) < train_size + max_test_items:
            return [], []

        # Shuffle items
        user_items = user_items.sample(frac=1, random_state=random_state).reset_index(drop=True)

        # Split into train and test
        train_items = user_items.iloc[:train_size]
        test_items = user_items.iloc[train_size:train_size + max_test_items]

        user_model = [
            {
                'item_id': row['item_id'],
                'item_name': row['item_name'],
                'rating': row['rating']
            }
            for _, row in train_items.iterrows()
        ]

        test_set = [
            {
                'item_id': row['item_id'],
                'item_name': row['item_name'],
                'rating': row['rating']
            }
            for _, row in test_items.iterrows()
        ]

        return user_model, test_set


class MovielensLoader(DatasetLoader):
    """Loader for Movielens dataset."""

    def load(self) -> pd.DataFrame:
        """Load Movielens ratings.csv"""
        # Movielens format: userId,movieId,rating,timestamp
        df = pd.read_csv(self.path)

        # Try to load movie titles if available
        movies_path = self.path.parent / "movies.csv"
        if movies_path.exists():
            movies = pd.read_csv(movies_path)
            df = df.merge(movies[['movieId', 'title']], on='movieId', how='left')
            df['item_name'] = df['title']
        else:
            df['item_name'] = df['movieId'].astype(str)

        # Standardize column names
        df = df.rename(columns={
            'userId': 'user_id',
            'movieId': 'item_id'
        })

        # Check rating range (no normalization)
        min_rating = df['rating'].min()
        max_rating = df['rating'].max()
        unique_ratings = sorted(df['rating'].unique())

        print(f"  MovieLens: {len(df):,} ratings, range [{min_rating}, {max_rating}]")
        print(f"  Unique values: {unique_ratings}")

        return df[['user_id', 'item_id', 'rating', 'item_name']]


class AmazonLoader(DatasetLoader):
    """Loader for Amazon Review datasets."""

    def load(self) -> pd.DataFrame:
        """Load Amazon JSON reviews"""
        
        # Load metadata first to get titles
        meta_path = self.path.parent / f"meta_{self.path.name}"
        item_titles = {}
        
        if meta_path.exists():
            print(f"  Loading metadata from {meta_path.name}...")
            with open(meta_path, 'r') as f:
                for line in f:
                    try:
                        meta = json.loads(line)
                        parent_asin = meta.get('parent_asin')
                        title = meta.get('title')
                        if parent_asin and title:
                            item_titles[parent_asin] = title
                    except (json.JSONDecodeError, ValueError):
                        continue
            print(f"  Loaded {len(item_titles)} titles from metadata")
        else:
            print(f"  Warning: Metadata file {meta_path.name} not found. Using review titles (may be inaccurate).")

        data = []

        with open(self.path, 'r') as f:
            for line in f:
                try:
                    review = json.loads(line)
                    parent_asin = review.get('parent_asin', review.get('asin', ''))
                    
                    # Use title from metadata if available, otherwise fallback
                    if parent_asin in item_titles:
                        item_name = item_titles[parent_asin]
                    else:
                        item_name = review.get('title', parent_asin)
                        
                    data.append({
                        'user_id': review.get('user_id', review.get('reviewerID', '')),
                        'item_id': parent_asin,
                        'rating': float(review.get('rating', review.get('overall', 0))),
                        'item_name': item_name
                    })
                except (json.JSONDecodeError, ValueError, KeyError):
                    continue

        df = pd.DataFrame(data)

        if len(df) == 0:
            return df

        # Check rating range (no normalization)
        min_rating = df['rating'].min()
        max_rating = df['rating'].max()
        unique_ratings = sorted(df['rating'].unique())

        print(f"  Amazon: {len(df):,} ratings, range [{min_rating}, {max_rating}]")
        print(f"  Unique values: {unique_ratings}")

        return df


class GoodreadsLoader(DatasetLoader):
    """Loader for Goodreads dataset."""

    def load(self) -> pd.DataFrame:
        """Load Goodreads interactions"""
        # Load book titles from metadata if available
        books_path = self.path.parent / 'goodreads_books.json'
        book_titles = {}

        if books_path.exists():
            print(f"  Loading book metadata from {books_path.name}...")
            with open(books_path, 'r') as f:
                for line in f:
                    try:
                        book = json.loads(line)
                        book_id = book.get('book_id')
                        title = book.get('title')
                        if book_id and title:
                            book_titles[str(book_id)] = title
                    except (json.JSONDecodeError, ValueError):
                        continue
            print(f"  Loaded {len(book_titles)} book titles from metadata")
        else:
            print(f"  Warning: {books_path.name} not found. Run setup_datasets.py to download it. Using book_id as item_name.")

        data = []

        with open(self.path, 'r') as f:
            for line in f:
                try:
                    interaction = json.loads(line)
                    book_id = str(interaction.get('book_id', ''))
                    data.append({
                        'user_id': interaction.get('user_id', ''),
                        'item_id': book_id,
                        'rating': float(interaction.get('rating', 0)),
                        'item_name': book_titles.get(book_id, book_id)
                    })
                except (json.JSONDecodeError, ValueError, KeyError):
                    continue

        df = pd.DataFrame(data)

        if len(df) == 0:
            return df

        # Check rating range (no normalization)
        min_rating = df['rating'].min()
        max_rating = df['rating'].max()
        unique_ratings = sorted(df['rating'].unique())

        print(f"  Goodreads: {len(df):,} ratings, range [{min_rating}, {max_rating}]")
        print(f"  Unique values: {unique_ratings}")

        return df


def get_dataset_loader(dataset_name: str, path: str) -> DatasetLoader:
    """Factory function to get appropriate dataset loader."""
    loaders = {
        'movielens': MovielensLoader,
        'amazon_clothing': AmazonLoader,
        'amazon_music': AmazonLoader,
        'amazon_appliances': AmazonLoader,
        'goodreads': GoodreadsLoader,
    }

    loader_class = loaders.get(dataset_name)
    if loader_class is None:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    return loader_class(path)


def get_valid_users(df: pd.DataFrame, min_items: int) -> List[str]:
    """Get users with at least min_items ratings."""
    user_counts = df.groupby('user_id').size()
    valid_users = user_counts[user_counts >= min_items].index.tolist()
    return valid_users
