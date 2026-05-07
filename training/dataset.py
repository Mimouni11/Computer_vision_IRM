"""
PyTorch Dataset for Movie Poster Multi-Task Learning
Loads images and labels from preprocessed CSV files
"""

import os
import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np


class MoviePosterDataset(Dataset):
    """
    Dataset for movie posters with genre and IMDB score labels

    Args:
        csv_path (str): Path to CSV file (train.csv, val.csv, or test.csv)
        transform: torchvision transforms to apply to images
        num_genres (int): Number of genre classes (default: 25)
    """

    def __init__(self, csv_path, transform=None, num_genres=25):
        self.df = pd.read_csv(csv_path)
        self.transform = transform
        self.num_genres = num_genres

        # Get the directory where the CSV file is located
        self.csv_dir = os.path.dirname(os.path.abspath(csv_path))

        # Images are in data/raw/genreimages/ - construct path relative to csv_dir
        # csv_dir is data/processed, so images are at ../raw/genreimages/
        self.images_dir = os.path.join(self.csv_dir, '..', 'raw', 'genreimages')

        # Get genre column names (all columns after 'imdb_score_norm')
        # CSV structure: Id, image_path, imdb_score_norm, then genre columns starting at index 3
        self.genre_columns = self.df.columns[3:3 + num_genres].tolist()

        # Verify we have the right number of genre columns
        assert len(self.genre_columns) == num_genres, \
            f"Expected {num_genres} genres, found {len(self.genre_columns)}"

        print(f"Loaded dataset: {len(self.df)} samples")
        print(f"Genre columns: {self.genre_columns}")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        """
        Get a single sample

        Returns:
            image: Transformed image tensor (C, H, W)
            genres: Multi-hot genre vector (num_genres,)
            score: Normalized IMDB score (1,)
        """
        row = self.df.iloc[idx]

        # Load image using the Id field to reference images in data/raw/genreimages/
        movie_id = row['Id']
        image_path = os.path.join(self.images_dir, f'{movie_id}.jpg')

        try:
            image = Image.open(image_path).convert('RGB')
        except Exception as e:
            print(f"Error loading image {image_path}: {e}")
            # Return a black image if loading fails
            image = Image.new('RGB', (182, 268), color='black')

        # Apply transforms
        if self.transform:
            image = self.transform(image)

        # Get genre labels (multi-hot vector)
        genres = torch.tensor(
            row[self.genre_columns].values.astype(np.float32),
            dtype=torch.float32
        )

        # Get score (normalized to 0-1)
        score = torch.tensor([row['imdb_score_norm']], dtype=torch.float32)

        return image, genres, score

    def get_genre_names(self):
        """Get list of genre names"""
        return self.genre_columns

    def get_sample_info(self, idx):
        """Get metadata for a sample (for debugging/visualization)"""
        row = self.df.iloc[idx]
        return {
            'id': row['Id'],
            'image_path': os.path.join(self.images_dir, f"{row['Id']}.jpg"),
            'score': row['imdb_score_norm'] * 10.0,  # Denormalize
            'genres': [self.genre_columns[i] for i, val in enumerate(row[self.genre_columns]) if val == 1]
        }


# Test the dataset
if __name__ == "__main__":
    from torchvision import transforms

    print("Testing MoviePosterDataset...")
    print("=" * 60)

    # Define transforms
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    # Load dataset (update path as needed)
    dataset = MoviePosterDataset(
        csv_path='data/processed/train.csv',
        transform=transform,
        num_genres=25
    )

    print(f"\nDataset size: {len(dataset)}")
    print(f"Genre names: {dataset.get_genre_names()}")

    # Test getting a sample
    print("\n" + "=" * 60)
    print("Testing sample retrieval...")

    image, genres, score = dataset[0]
    print(f"Image shape: {image.shape}")
    print(f"Genres shape: {genres.shape}")
    print(f"Score shape: {score.shape}")
    print(f"Score value: {score.item():.3f}")

    # Get sample info
    info = dataset.get_sample_info(0)
    print(f"\nSample info:")
    print(f"  ID: {info['id']}")
    print(f"  IMDB Score: {info['score']:.1f}")
    print(f"  Genres: {info['genres']}")

    # Test batch loading
    print("\n" + "=" * 60)
    print("Testing batch loading...")

    from torch.utils.data import DataLoader

    loader = DataLoader(dataset, batch_size=4, shuffle=True)
    images_batch, genres_batch, scores_batch = next(iter(loader))

    print(f"Batch images shape: {images_batch.shape}")
    print(f"Batch genres shape: {genres_batch.shape}")
    print(f"Batch scores shape: {scores_batch.shape}")

    print("\n" + "=" * 60)
    print("✅ Dataset test passed!")