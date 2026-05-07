"""
Inference Script for Movie Poster Multi-Task Model
Run predictions on a single image from command line.

Usage:
    python training/inference.py path/to/poster.jpg
    python training/inference.py path/to/poster.jpg --threshold 0.3
    python training/inference.py path/to/poster.jpg --top_k 5
"""

import torch
from torchvision import transforms
from PIL import Image
import argparse
import os
import sys

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.multi_task_model import MoviePosterMultiTaskModel


# Default genre names (same order as training)
GENRE_NAMES = [
    'Action', 'Adventure', 'Animation', 'Biography', 'Comedy',
    'Crime', 'Documentary', 'Drama', 'Family', 'Fantasy',
    'History', 'Horror', 'Music', 'Musical', 'Mystery',
    'N/A', 'News', 'Reality-TV', 'Romance', 'Sci-Fi',
    'Short', 'Sport', 'Thriller', 'War', 'Western'
]


def get_transform(image_size=224):
    """Get the same transforms used during training/evaluation."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])


def load_model(checkpoint_path, device):
    """Load the trained model."""
    model = MoviePosterMultiTaskModel(
        num_genres=25,
        pretrained_backbone=False,  # Don't need pretrained weights, loading from checkpoint
        freeze_early_layers=False
    )

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()

    return model


def predict(model, image_path, device, threshold=0.1, top_k=None):
    """Run prediction on a single image."""
    # Load and transform image
    image = Image.open(image_path).convert('RGB')
    transform = get_transform()
    image_tensor = transform(image).unsqueeze(0).to(device)

    # Run inference
    with torch.no_grad():
        genre_probs, score_pred = model(image_tensor)

    # Process outputs
    genre_probs = genre_probs.cpu().numpy()[0]
    score_normalized = score_pred.cpu().numpy()[0][0]
    score_imdb = score_normalized * 9 + 1  # Convert to 1-10 scale

    # Get predicted genres
    if top_k:
        # Get top K genres by probability
        top_indices = genre_probs.argsort()[-top_k:][::-1]
        predicted_genres = [(GENRE_NAMES[i], genre_probs[i]) for i in top_indices]
    else:
        # Get genres above threshold
        predicted_genres = [
            (GENRE_NAMES[i], genre_probs[i])
            for i in range(len(genre_probs))
            if genre_probs[i] >= threshold
        ]
        predicted_genres.sort(key=lambda x: x[1], reverse=True)

    return predicted_genres, score_imdb, genre_probs


def main():
    parser = argparse.ArgumentParser(description='Predict genres and score for a movie poster')
    parser.add_argument('image_path', type=str, help='Path to the movie poster image')
    # Default checkpoint path relative to this script
    default_checkpoint = os.path.join(os.path.dirname(__file__), 'checkpoints', 'best_model.pth')
    parser.add_argument('--checkpoint', type=str, default=default_checkpoint,
                        help='Path to model checkpoint')
    parser.add_argument('--threshold', type=float, default=0.1,
                        help='Probability threshold for genre prediction (default: 0.1)')
    parser.add_argument('--top_k', type=int, default=None,
                        help='Show top K genres instead of using threshold')
    parser.add_argument('--show_all', action='store_true',
                        help='Show probabilities for all genres')
    args = parser.parse_args()

    # Validate image path
    if not os.path.exists(args.image_path):
        print(f"Error: Image not found: {args.image_path}")
        sys.exit(1)

    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load model
    if not os.path.exists(args.checkpoint):
        print(f"Error: Checkpoint not found: {args.checkpoint}")
        sys.exit(1)

    print(f"Loading model from {args.checkpoint}...")
    model = load_model(args.checkpoint, device)
    print(f"Using device: {device}")

    # Run prediction
    print(f"\nAnalyzing: {args.image_path}")
    print("=" * 50)

    predicted_genres, score_imdb, all_probs = predict(
        model, args.image_path, device,
        threshold=args.threshold,
        top_k=args.top_k
    )

    # Display results
    print(f"\nPredicted IMDB Score: {score_imdb:.1f}/10")
    print(f"\nPredicted Genres (threshold={args.threshold}):")

    if predicted_genres:
        for genre, prob in predicted_genres:
            bar = "#" * int(prob * 20)
            print(f"  {genre:15s} {prob:.3f} |{bar}")
    else:
        print("  No genres above threshold")

    # Show all probabilities if requested
    if args.show_all:
        print(f"\nAll Genre Probabilities:")
        sorted_genres = sorted(
            [(GENRE_NAMES[i], all_probs[i]) for i in range(len(all_probs))],
            key=lambda x: x[1], reverse=True
        )
        for genre, prob in sorted_genres:
            bar = "#" * int(prob * 20)
            print(f"  {genre:15s} {prob:.3f} |{bar}")

    print("\n" + "=" * 50)


if __name__ == "__main__":
    main()
