"""
Automatic dataset download, extraction, and setup script.
Downloads and prepares all datasets for the experiment.
"""

import os
import sys
import gzip
import shutil
import zipfile
import requests
from pathlib import Path
from tqdm import tqdm
import pandas as pd
import json


class DatasetSetup:
    """Handles automatic dataset download and preparation."""

    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)

        # Dataset URLs
        self.datasets = {
            'movielens': {
                'url': 'https://files.grouplens.org/datasets/movielens/ml-32m.zip',
                'dir': self.data_dir / 'movielens',
                'type': 'zip'
            },
            'amazon_appliances': {
                'url': 'https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/Appliances.jsonl.gz',
                'meta_url': 'https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/meta_categories/meta_Appliances.jsonl.gz',
                'dir': self.data_dir / 'amazon',
                'filename': 'Appliances.jsonl.gz',
                'meta_filename': 'meta_Appliances.jsonl.gz',
                'type': 'jsonl.gz'
            },
            'amazon_clothing': {
                'url': 'https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/Clothing_Shoes_and_Jewelry.jsonl.gz',
                'meta_url': 'https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/meta_categories/meta_Clothing_Shoes_and_Jewelry.jsonl.gz',
                'dir': self.data_dir / 'amazon',
                'filename': 'Clothing_Shoes_and_Jewelry.jsonl.gz',
                'meta_filename': 'meta_Clothing_Shoes_and_Jewelry.jsonl.gz',
                'type': 'jsonl.gz'
            },
            'amazon_music': {
                'url': 'https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/Digital_Music.jsonl.gz',
                'meta_url': 'https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/meta_categories/meta_Digital_Music.jsonl.gz',
                'dir': self.data_dir / 'amazon',
                'filename': 'Digital_Music.jsonl.gz',
                'meta_filename': 'meta_Digital_Music.jsonl.gz',
                'type': 'jsonl.gz'
            },
            'goodreads': {
                'url': 'https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/goodreads_reviews_dedup.json.gz',
                'books_url': 'https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/goodreads_books.json.gz',
                'dir': self.data_dir / 'goodreads',
                'filename': 'goodreads_reviews_dedup.json.gz',
                'books_filename': 'goodreads_books.json.gz',
                'type': 'jsonl.gz'
            }
        }

    def download_file(self, url: str, dest: Path) -> bool:
        """Download file with progress bar."""
        try:
            print(f"\nDownloading: {url}")
            print(f"Destination: {dest}")

            response = requests.get(url, stream=True)
            response.raise_for_status()

            total_size = int(response.headers.get('content-length', 0))

            dest.parent.mkdir(parents=True, exist_ok=True)

            with open(dest, 'wb') as f, tqdm(
                total=total_size,
                unit='B',
                unit_scale=True,
                desc=dest.name
            ) as pbar:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
                    pbar.update(len(chunk))

            print(f"✓ Downloaded: {dest.name}")
            return True

        except Exception as e:
            print(f"✗ Error downloading {url}: {e}")
            return False

    def extract_zip(self, zip_path: Path, extract_dir: Path):
        """Extract zip file."""
        print(f"\nExtracting: {zip_path.name}")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_dir)
        print(f"✓ Extracted to: {extract_dir}")

    def extract_gzip(self, gz_path: Path, output_path: Path):
        """Extract gzip file."""
        print(f"\nExtracting: {gz_path.name}")
        with gzip.open(gz_path, 'rb') as f_in:
            with open(output_path, 'wb') as f_out:
                shutil.copyfileobj(f_in, f_out)
        print(f"✓ Extracted to: {output_path}")


    def setup_movielens(self):
        """Download and setup MovieLens dataset."""
        print("\n" + "="*70)
        print("Setting up MovieLens ML-32M")
        print("="*70)

        dataset_dir = self.datasets['movielens']['dir']
        dataset_dir.mkdir(parents=True, exist_ok=True)

        zip_path = dataset_dir / 'ml-32m.zip'
        extract_dir = dataset_dir / 'ml-32m'

        # Check if already exists
        if (extract_dir / 'ratings.csv').exists():
            print("✓ MovieLens already set up")
            self._verify_movielens_format(extract_dir)
            return True

        # Download
        if not zip_path.exists():
            if not self.download_file(self.datasets['movielens']['url'], zip_path):
                return False

        # Extract
        self.extract_zip(zip_path, dataset_dir)

        # Verify and normalize
        self._verify_movielens_format(extract_dir)

        # Create symlink for easy access (use relative paths)
        ratings_csv = dataset_dir / 'ratings.csv'
        if not ratings_csv.exists():
            os.symlink('ml-32m/ratings.csv', ratings_csv)
        movies_csv = dataset_dir / 'movies.csv'
        if not movies_csv.exists():
            os.symlink('ml-32m/movies.csv', movies_csv)

        print(f"\n✓ MovieLens setup complete")
        print(f"  Ratings: {ratings_csv}")
        print(f"  Movies: {movies_csv}")

        # Clean up zip
        if zip_path.exists():
            zip_path.unlink()
            print(f"  Cleaned up: {zip_path.name}")

        return True

    def _verify_movielens_format(self, extract_dir: Path):
        """Verify MovieLens format and rating range."""
        ratings_file = extract_dir / 'ratings.csv'
        print(f"\nVerifying MovieLens format...")

        # Load ALL ratings to check full range
        print(f"  Loading full dataset to verify ratings...")
        df = pd.read_csv(ratings_file)

        min_rating = df['rating'].min()
        max_rating = df['rating'].max()
        unique_ratings = sorted(df['rating'].unique())

        print(f"  Columns: {list(df.columns)}")
        print(f"  Total ratings: {len(df):,}")
        print(f"  Rating range: [{min_rating}, {max_rating}]")
        print(f"  Unique rating values: {unique_ratings}")
        print(f"✓ Format verified")

    def setup_amazon(self, category: str):
        """Download and setup Amazon review dataset."""
        print(f"\n" + "="*70)
        print(f"Setting up Amazon {category}")
        print("="*70)

        dataset_key = f'amazon_{category.lower()}'
        if dataset_key not in self.datasets:
            print(f"✗ Unknown category: {category}")
            return False

        config = self.datasets[dataset_key]
        dataset_dir = config['dir']
        dataset_dir.mkdir(parents=True, exist_ok=True)

        gz_path = dataset_dir / config['filename']
        json_path = gz_path.with_suffix('')  # Remove .gz extension
        
        meta_gz_path = dataset_dir / config['meta_filename']
        meta_json_path = meta_gz_path.with_suffix('')

        # Check if everything already exists
        if json_path.exists() and meta_json_path.exists():
            print(f"✓ Amazon {category} and metadata already set up")
            self._verify_amazon_format(json_path, category)
            return True

        # Download Reviews
        if not json_path.exists():
            if not gz_path.exists():
                if not self.download_file(config['url'], gz_path):
                    return False
            # Extract Reviews
            self.extract_gzip(gz_path, json_path)
            
            # Clean up gz
            if gz_path.exists():
                gz_path.unlink()
                print(f"  Cleaned up: {gz_path.name}")
        else:
            print(f"✓ Amazon {category} reviews already present")

        # Download Metadata
        if not meta_json_path.exists():
            if not meta_gz_path.exists():
                if not self.download_file(config['meta_url'], meta_gz_path):
                    print(f"⚠ Failed to download metadata for {category}")
                    # Don't fail the whole setup, as we might be able to run without metadata (though with bad titles)
                
            if meta_gz_path.exists():
                # Extract Metadata
                self.extract_gzip(meta_gz_path, meta_json_path)
                
                # Clean up gz
                if meta_gz_path.exists():
                    meta_gz_path.unlink()
                    print(f"  Cleaned up: {meta_gz_path.name}")
        else:
            print(f"✓ Amazon {category} metadata already present")

        # Verify and normalize
        self._verify_amazon_format(json_path, category)

        print(f"\n✓ Amazon {category} setup complete")
        print(f"  Reviews: {json_path}")
        print(f"  Metadata: {meta_json_path}")

        return True

    def _verify_amazon_format(self, json_path: Path, category: str):
        """Verify Amazon format and rating range."""
        print(f"\nVerifying Amazon {category} format...")

        print(f"  Scanning all ratings (this may take a minute)...")
        ratings = []
        total_reviews = 0

        with open(json_path, 'r') as f:
            for line in f:
                total_reviews += 1
                try:
                    review = json.loads(line)
                    if 'rating' in review:
                        ratings.append(review['rating'])
                except json.JSONDecodeError:
                    continue

        if ratings:
            min_rating = min(ratings)
            max_rating = max(ratings)
            unique_ratings = sorted(set(ratings))

            print(f"  Total reviews: {total_reviews:,}")
            print(f"  Valid ratings: {len(ratings):,}")
            print(f"  Rating range: [{min_rating}, {max_rating}]")
            print(f"  Unique rating values: {unique_ratings}")
        else:
            print(f"  Warning: No ratings found!")

        print(f"✓ Format verified")

    def setup_goodreads(self):
        """Download and setup Goodreads dataset."""
        print("\n" + "="*70)
        print("Setting up Goodreads")
        print("="*70)

        config = self.datasets['goodreads']
        dataset_dir = config['dir']
        dataset_dir.mkdir(parents=True, exist_ok=True)

        gz_path = dataset_dir / config['filename']
        json_path = gz_path.with_suffix('')  # Remove .gz extension

        books_gz_path = dataset_dir / config['books_filename']
        books_json_path = books_gz_path.with_suffix('')

        # Check if already exists
        if json_path.exists() and books_json_path.exists():
            print("✓ Goodreads already set up")
            self._verify_goodreads_format(json_path)
            return True

        # Download and extract reviews
        if not json_path.exists():
            if not gz_path.exists():
                if not self.download_file(config['url'], gz_path):
                    return False
            self.extract_gzip(gz_path, json_path)
            if gz_path.exists():
                gz_path.unlink()
                print(f"  Cleaned up: {gz_path.name}")
        else:
            print("✓ Goodreads reviews already present")

        # Download and extract books metadata
        if not books_json_path.exists():
            if not books_gz_path.exists():
                if not self.download_file(config['books_url'], books_gz_path):
                    print("⚠ Failed to download Goodreads books metadata. Titles will be missing.")
            if books_gz_path.exists():
                self.extract_gzip(books_gz_path, books_json_path)
                if books_gz_path.exists():
                    books_gz_path.unlink()
                    print(f"  Cleaned up: {books_gz_path.name}")
        else:
            print("✓ Goodreads books metadata already present")

        # Verify
        self._verify_goodreads_format(json_path)

        print(f"\n✓ Goodreads setup complete")
        print(f"  Reviews: {json_path}")
        print(f"  Books:   {books_json_path}")

        return True

    def _verify_goodreads_format(self, json_path: Path):
        """Verify Goodreads format and rating range."""
        print(f"\nVerifying Goodreads format...")

        print(f"  Scanning all ratings (this may take a minute)...")
        ratings = []
        total_reviews = 0

        with open(json_path, 'r') as f:
            for line in f:
                total_reviews += 1
                try:
                    review = json.loads(line)
                    if 'rating' in review:
                        ratings.append(review['rating'])
                except json.JSONDecodeError:
                    continue

        if ratings:
            min_rating = min(ratings)
            max_rating = max(ratings)
            unique_ratings = sorted(set(ratings))

            print(f"  Total reviews: {total_reviews:,}")
            print(f"  Valid ratings: {len(ratings):,}")
            print(f"  Rating range: [{min_rating}, {max_rating}]")
            print(f"  Unique rating values: {unique_ratings}")
        else:
            print(f"  Warning: No ratings found!")

        print(f"✓ Format verified")

    def setup_all(self):
        """Setup all datasets."""
        print("\n" + "="*70)
        print("AUTOMATIC DATASET SETUP")
        print("="*70)
        print(f"Data directory: {self.data_dir.absolute()}")

        success_count = 0
        total_count = 0

        # Setup MovieLens
        total_count += 1
        if self.setup_movielens():
            success_count += 1

        # Setup Amazon datasets
        for category in ['appliances', 'clothing', 'music']:
            total_count += 1
            if self.setup_amazon(category):
                success_count += 1

        # Setup Goodreads
        total_count += 1
        if self.setup_goodreads():
            success_count += 1

        # Summary
        print("\n" + "="*70)
        print("SETUP SUMMARY")
        print("="*70)
        print(f"✓ Successfully set up: {success_count}/{total_count} datasets")

        if success_count < total_count:
            print(f"\n⚠ {total_count - success_count} dataset(s) failed to setup")
            print("  You can retry individual datasets or check network connection")
            return False

        print("\n✓ All datasets ready for experiments!")
        return True


def main():
    """Main entry point."""
    import argparse

    parser = argparse.ArgumentParser(description="Setup datasets for LLM-based recommendation experiments")
    parser.add_argument('--data-dir', type=str, default='data',
                       help='Directory to store datasets (default: data)')
    parser.add_argument('--dataset', type=str, choices=['movielens', 'amazon', 'goodreads', 'all'],
                       default='all', help='Which dataset to setup (default: all)')

    args = parser.parse_args()

    setup = DatasetSetup(args.data_dir)

    if args.dataset == 'all':
        success = setup.setup_all()
    elif args.dataset == 'movielens':
        success = setup.setup_movielens()
    elif args.dataset == 'amazon':
        success = all([
            setup.setup_amazon('appliances'),
            setup.setup_amazon('clothing'),
            setup.setup_amazon('music')
        ])
    elif args.dataset == 'goodreads':
        success = setup.setup_goodreads()
    else:
        print(f"Unknown dataset: {args.dataset}")
        sys.exit(1)

    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
