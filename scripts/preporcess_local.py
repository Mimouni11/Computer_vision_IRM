import os
import pandas as pd
import numpy as np
from PIL import Image
from pathlib import Path
from sklearn.model_selection import train_test_split
import shutil

# Paths
RAW_CSV = "../data/raw/MovieGenre.csv"
SOURCE_IMAGES = "../data/SampleMoviePosters/SampleMoviePosters"
PROCESSED_DIR = "data/processed"
IMAGES_DIR = os.path.join(PROCESSED_DIR, "images")

# Create directories
os.makedirs(IMAGES_DIR, exist_ok=True)


def main():
    print("=" * 60)
    print("PREPROCESSING WITH EXISTING IMAGES")
    print("=" * 60)

    # Load CSV
    print("\nLoading CSV...")
    df = pd.read_csv(RAW_CSV, encoding='latin-1')
    print(f"Total movies in CSV: {len(df)}")

    # Get list of available image IDs from SampleMoviePosters folder
    print(f"\nScanning images in {SOURCE_IMAGES}...")
    available_images = {}
    for img_file in os.listdir(SOURCE_IMAGES):
        if img_file.endswith('.jpg'):
            # Extract ID (filename without .jpg)
            img_id = img_file[:-4]
            available_images[img_id] = img_file

    print(f"Found {len(available_images)} images")

    # Filter DataFrame to only include movies with available images
    # The imdbId in CSV might have 'tt' prefix, but image filenames are just numbers
    print("\nMatching CSV entries with available images...")
    df['image_id'] = df['imdbId'].astype(str).str.replace('tt', '')
    df_filtered = df[df['image_id'].isin(available_images.keys())].copy()

    print(f"Matched {len(df_filtered)} movies with images")

    if len(df_filtered) == 0:
        print("\n⚠️ No matches found! Checking image ID format...")
        print(f"Sample CSV imdbId: {df['imdbId'].iloc[0]}")
        print(f"Sample image file: {list(available_images.keys())[0]}")

        # Try direct matching without 'tt' removal
        df_filtered = df[df['imdbId'].astype(str).isin(available_images.keys())].copy()
        print(f"Direct match attempt: {len(df_filtered)} movies")

        if len(df_filtered) == 0:
            print("\n❌ Still no matches. Manual intervention needed.")
            print("Please check if CSV imdbId format matches image filenames.")
            return

    # Copy/verify images and add paths
    print("\nVerifying images and creating processed dataset...")
    valid_indices = []

    for idx, row in df_filtered.iterrows():
        img_id = row['image_id']
        source_path = os.path.join(SOURCE_IMAGES, f"{img_id}.jpg")
        dest_path = os.path.join(IMAGES_DIR, f"{img_id}.jpg")

        # Verify image can be opened
        try:
            with Image.open(source_path) as img:
                # Convert to RGB and verify
                img = img.convert('RGB')
                # Copy to processed directory
                if not os.path.exists(dest_path):
                    shutil.copy2(source_path, dest_path)
                valid_indices.append(idx)
        except Exception as e:
            print(f"Failed to process {img_id}.jpg: {e}")
            continue

    # Keep only valid images
    df_filtered = df_filtered.loc[valid_indices].copy()
    print(f"Valid images after verification: {len(df_filtered)}")

    # Add image path column
    df_filtered['image_path'] = df_filtered['image_id'].apply(
        lambda x: os.path.join(IMAGES_DIR, f"{x}.jpg")
    )

    # Process genres (multi-hot encoding)
    print("\nProcessing genres...")
    all_genres = set()
    for genres_str in df_filtered['Genre']:
        genres = [g.strip() for g in str(genres_str).split('|') if g.strip()]
        all_genres.update(genres)

    # Remove empty string and 'Genre' if present
    all_genres.discard('')
    all_genres.discard('Genre')
    all_genres = sorted(list(all_genres))

    print(f"Found {len(all_genres)} unique genres:")
    print(all_genres)

    # Create genre columns (multi-hot encoding)
    for genre in all_genres:
        df_filtered[genre] = df_filtered['Genre'].apply(
            lambda x: 1 if genre in str(x).split('|') else 0
        )

    # Normalize IMDB scores (1-10 → 0-1)
    df_filtered['imdb_score_norm'] = df_filtered['IMDB Score'] / 10.0

    # Split dataset: 70% train, 15% val, 15% test
    print("\nSplitting dataset...")
    train_df, temp_df = train_test_split(df_filtered, test_size=0.3, random_state=42)
    val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42)

    print(f"Train: {len(train_df)} samples ({len(train_df) / len(df_filtered) * 100:.1f}%)")
    print(f"Val: {len(val_df)} samples ({len(val_df) / len(df_filtered) * 100:.1f}%)")
    print(f"Test: {len(test_df)} samples ({len(test_df) / len(df_filtered) * 100:.1f}%)")

    # Select columns to save
    columns_to_save = ['imdbId', 'Title', 'image_path', 'imdb_score_norm'] + all_genres

    # Save splits
    train_df[columns_to_save].to_csv(os.path.join(PROCESSED_DIR, 'train.csv'), index=False)
    val_df[columns_to_save].to_csv(os.path.join(PROCESSED_DIR, 'val.csv'), index=False)
    test_df[columns_to_save].to_csv(os.path.join(PROCESSED_DIR, 'test.csv'), index=False)

    print("\n" + "=" * 60)
    print("✅ PREPROCESSING COMPLETE!")
    print("=" * 60)
    print(f"\nFiles saved to {PROCESSED_DIR}/")
    print(f"- train.csv: {len(train_df)} samples")
    print(f"- val.csv: {len(val_df)} samples")
    print(f"- test.csv: {len(test_df)} samples")
    print(f"- images/: {len(df_filtered)} images")
    print(f"\nGenre labels: {len(all_genres)} classes")
    print(f"Image size: 268x182 (standard from dataset)")
    print("\n🚀 Ready for training!")

    # Show some stats
    print("\n" + "=" * 60)
    print("DATASET STATISTICS")
    print("=" * 60)
    print(f"IMDB Score range: {df_filtered['IMDB Score'].min():.1f} - {df_filtered['IMDB Score'].max():.1f}")
    print(f"Average score: {df_filtered['IMDB Score'].mean():.2f}")
    print("\nTop 5 most common genres:")
    genre_counts = df_filtered[all_genres].sum().sort_values(ascending=False)
    for genre, count in genre_counts.head(5).items():
        print(f"  {genre}: {count} movies ({count / len(df_filtered) * 100:.1f}%)")


if __name__ == "__main__":
    main()