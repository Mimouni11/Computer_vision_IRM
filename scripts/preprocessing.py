"""
Preprocessing Script for 7K Dataset with Scores
Creates train/val/test splits with both genres and IMDB ratings
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import os


def preprocess_7k_dataset():
    """
    Preprocess the 7K dataset with scores
    Creates train/val/test splits in data/processed/
    """
    print("=" * 60)
    print("PREPROCESSING 7K DATASET WITH SCORES")
    print("=" * 60)

    # Paths
    INPUT_CSV = "../data/raw/genredataset_with_scores.csv"
    OUTPUT_DIR = "../data/processed"
    IMAGES_DIR = "../data/raw/genreimages"

    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"\nLoading: {INPUT_CSV}")
    df = pd.read_csv(INPUT_CSV)

    print(f"Total samples: {len(df)}")

    # Check for scores
    if 'imdbRating' not in df.columns:
        print("❌ ERROR: imdbRating column not found!")
        return

    # Filter out movies without scores
    df_with_scores = df[df['imdbRating'].notna()].copy()
    print(f"Samples with scores: {len(df_with_scores)}")
    print(f"Samples without scores: {len(df) - len(df_with_scores)}")

    # Normalize scores (0-1 range for training)
    min_score = df_with_scores['imdbRating'].min()
    max_score = df_with_scores['imdbRating'].max()
    df_with_scores['imdb_score_norm'] = (df_with_scores['imdbRating'] - min_score) / (max_score - min_score)

    print(f"\nScore statistics:")
    print(f"  Min: {min_score:.2f}")
    print(f"  Max: {max_score:.2f}")
    print(f"  Mean: {df_with_scores['imdbRating'].mean():.2f}")
    print(f"  Std: {df_with_scores['imdbRating'].std():.2f}")
    print(f"  Normalized range: 0.0 - 1.0")

    # Add image paths
    df_with_scores['image_path'] = df_with_scores['Id'].apply(
        lambda x: os.path.join(IMAGES_DIR, f"{x}.jpg")
    )

    # Get genre columns (all columns after 'Genre' that are 0/1)
    # Assuming columns are: Id, Genre, Action, Adventure, ..., imdbRating, imdb_score_norm
    genre_columns = []
    for col in df_with_scores.columns:
        if col not in ['Id', 'Genre', 'imdbRating', 'imdb_score_norm', 'image_path']:
            # Check if it's a binary column (0/1)
            unique_vals = df_with_scores[col].unique()
            if set(unique_vals).issubset({0, 1, 0.0, 1.0}):
                genre_columns.append(col)

    print(f"\nFound {len(genre_columns)} genre columns:")
    print(f"  {genre_columns}")

    # Split: 70% train, 15% val, 15% test
    print("\nSplitting dataset...")
    train_df, temp_df = train_test_split(df_with_scores, test_size=0.3, random_state=42)
    val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42)

    print(f"  Train: {len(train_df)} samples")
    print(f"  Val:   {len(val_df)} samples")
    print(f"  Test:  {len(test_df)} samples")

    # Select columns to save
    columns_to_save = ['Id', 'image_path', 'imdb_score_norm'] + genre_columns

    # Save splits
    train_path = os.path.join(OUTPUT_DIR, 'train.csv')
    val_path = os.path.join(OUTPUT_DIR, 'val.csv')
    test_path = os.path.join(OUTPUT_DIR, 'test.csv')

    train_df[columns_to_save].to_csv(train_path, index=False)
    val_df[columns_to_save].to_csv(val_path, index=False)
    test_df[columns_to_save].to_csv(test_path, index=False)

    print(f"\n✅ Files saved:")
    print(f"  {train_path}")
    print(f"  {val_path}")
    print(f"  {test_path}")

    # Verify images exist
    print("\nVerifying images...")
    missing_images = 0
    for image_path in train_df['image_path'].head(10):
        if not os.path.exists(image_path):
            missing_images += 1
            print(f"  ⚠️  Missing: {image_path}")

    if missing_images > 0:
        print(f"\n⚠️  Warning: {missing_images}/10 sample images are missing!")
        print("  Make sure images are in: data/raw/genreimages/")
    else:
        print("  ✅ Sample images verified!")

    print("\n" + "=" * 60)
    print("✅ PREPROCESSING COMPLETE!")
    print("=" * 60)
    print(f"Ready to train multi-task model on {len(df_with_scores)} samples!")
    print("=" * 60)


if __name__ == "__main__":
    preprocess_7k_dataset()