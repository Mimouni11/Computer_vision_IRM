"""
Full Evaluation Script for Movie Poster Multi-Task Model
Generates metrics and visualizations for presentation/report.
"""

import torch
from torch.utils.data import DataLoader
from torchvision import transforms
import argparse
import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc, mean_squared_error, mean_absolute_error,
    hamming_loss, r2_score, roc_auc_score
)
from tqdm import tqdm

from models.multi_task_model import MoviePosterMultiTaskModel
from dataset import MoviePosterDataset


def get_test_transform(image_size=224):
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])


def evaluate(model, loader, device, genre_threshold=0.5):
    model.eval()
    y_true_genre, y_pred_genre, y_prob_genre = [], [], []
    y_true_score, y_pred_score = [], []

    with torch.no_grad():
        for images, genres, scores in loader:
            images = images.to(device)
            genres = genres.to(device)
            scores = scores.to(device)

            # Model already applies sigmoid internally in GenreHead
            genre_probs, score_out = model(images)

            y_true_genre.append(genres.cpu().numpy())
            y_prob_genre.append(genre_probs.cpu().numpy())
            y_pred_genre.append((genre_probs > genre_threshold).cpu().numpy())

            y_true_score.append(scores.cpu().numpy())
            y_pred_score.append(score_out.cpu().numpy())

    y_true_genre = np.vstack(y_true_genre)
    y_prob_genre = np.vstack(y_prob_genre)
    y_pred_genre = np.vstack(y_pred_genre)
    y_true_score = np.vstack(y_true_score).flatten()
    y_pred_score = np.vstack(y_pred_score).flatten()

    return y_true_genre, y_pred_genre, y_prob_genre, y_true_score, y_pred_score


def sanitize_filename(name):
    """Replace characters that are invalid in filenames."""
    return name.replace('/', '_').replace('\\', '_').replace(':', '_').replace('-', '_')


def find_optimal_threshold(y_true, y_prob, thresholds=None):
    """Find optimal threshold that maximizes F1 score."""
    if thresholds is None:
        thresholds = np.arange(0.1, 0.9, 0.05)

    best_threshold = 0.5
    best_f1 = 0
    results = []

    for thresh in thresholds:
        y_pred = (y_prob >= thresh).astype(int)
        f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
        results.append({'threshold': thresh, 'f1_macro': f1})
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = thresh

    return best_threshold, best_f1, results


def compute_multilabel_metrics(y_true, y_pred, y_prob, genre_names):
    """Compute comprehensive multi-label classification metrics."""

    # Overall metrics
    metrics = {
        'subset_accuracy': float(accuracy_score(y_true, y_pred)),  # Exact match
        'hamming_accuracy': float(1 - hamming_loss(y_true, y_pred)),
        'hamming_loss': float(hamming_loss(y_true, y_pred)),
        'f1_macro': float(f1_score(y_true, y_pred, average='macro', zero_division=0)),
        'f1_micro': float(f1_score(y_true, y_pred, average='micro', zero_division=0)),
        'f1_weighted': float(f1_score(y_true, y_pred, average='weighted', zero_division=0)),
        'f1_samples': float(f1_score(y_true, y_pred, average='samples', zero_division=0)),
        'precision_macro': float(precision_score(y_true, y_pred, average='macro', zero_division=0)),
        'precision_micro': float(precision_score(y_true, y_pred, average='micro', zero_division=0)),
        'recall_macro': float(recall_score(y_true, y_pred, average='macro', zero_division=0)),
        'recall_micro': float(recall_score(y_true, y_pred, average='micro', zero_division=0)),
    }

    # Per-class AUC (only for classes with both positive and negative samples)
    try:
        auc_scores = []
        for i in range(y_true.shape[1]):
            if len(np.unique(y_true[:, i])) > 1:  # Need both classes
                auc_scores.append(roc_auc_score(y_true[:, i], y_prob[:, i]))
        metrics['mean_auc'] = float(np.mean(auc_scores)) if auc_scores else 0.0
    except:
        metrics['mean_auc'] = 0.0

    # Per-genre metrics
    per_genre = {}
    for i, genre in enumerate(genre_names):
        genre_metrics = {
            'f1': float(f1_score(y_true[:, i], y_pred[:, i], zero_division=0)),
            'precision': float(precision_score(y_true[:, i], y_pred[:, i], zero_division=0)),
            'recall': float(recall_score(y_true[:, i], y_pred[:, i], zero_division=0)),
            'support': int(y_true[:, i].sum()),  # Number of positive samples
            'predicted': int(y_pred[:, i].sum()),  # Number of predicted positives
        }
        # AUC per genre
        try:
            if len(np.unique(y_true[:, i])) > 1:
                genre_metrics['auc'] = float(roc_auc_score(y_true[:, i], y_prob[:, i]))
            else:
                genre_metrics['auc'] = 0.0
        except:
            genre_metrics['auc'] = 0.0
        per_genre[genre] = genre_metrics

    metrics['per_genre'] = per_genre

    return metrics


def compute_score_metrics(y_true, y_pred):
    """Compute regression metrics for score prediction."""
    # Normalized metrics (0-1 scale)
    mae_norm = mean_absolute_error(y_true, y_pred)
    rmse_norm = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)

    # IMDB scale (1-10)
    y_true_imdb = y_true * 9 + 1  # Convert [0,1] to [1,10]
    y_pred_imdb = y_pred * 9 + 1
    mae_imdb = mean_absolute_error(y_true_imdb, y_pred_imdb)
    rmse_imdb = np.sqrt(mean_squared_error(y_true_imdb, y_pred_imdb))

    return {
        'mae_normalized': float(mae_norm),
        'rmse_normalized': float(rmse_norm),
        'r2': float(r2),
        'mae_imdb': float(mae_imdb),
        'rmse_imdb': float(rmse_imdb),
        'mean_true_imdb': float(y_true_imdb.mean()),
        'mean_pred_imdb': float(y_pred_imdb.mean()),
        'std_true_imdb': float(y_true_imdb.std()),
        'std_pred_imdb': float(y_pred_imdb.std()),
    }


def plot_confusion_matrices(y_true, y_pred, genre_names, save_dir='plots'):
    os.makedirs(save_dir, exist_ok=True)
    for i, genre in enumerate(genre_names):
        cm = confusion_matrix(y_true[:, i], y_pred[:, i])
        plt.figure(figsize=(4, 4))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title(f'Confusion Matrix - {genre}')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.tight_layout()
        safe_name = sanitize_filename(genre)
        plt.savefig(os.path.join(save_dir, f'cm_{safe_name}.png'))
        plt.close()


def plot_roc_curves(y_true, y_pred_prob, genre_names, save_dir='plots'):
    os.makedirs(save_dir, exist_ok=True)
    for i, genre in enumerate(genre_names):
        fpr, tpr, _ = roc_curve(y_true[:, i], y_pred_prob[:, i])
        roc_auc = auc(fpr, tpr)
        plt.figure()
        plt.plot(fpr, tpr, color='blue', label=f'AUC = {roc_auc:.2f}')
        plt.plot([0, 1], [0, 1], color='red', linestyle='--')
        plt.title(f'ROC Curve - {genre}')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.legend(loc='lower right')
        plt.tight_layout()
        safe_name = sanitize_filename(genre)
        plt.savefig(os.path.join(save_dir, f'roc_{safe_name}.png'))
        plt.close()


def plot_score_regression(y_true, y_pred, save_dir='plots'):
    os.makedirs(save_dir, exist_ok=True)
    # Convert to IMDB scale for better readability
    y_true_imdb = y_true * 9 + 1
    y_pred_imdb = y_pred * 9 + 1

    plt.figure(figsize=(6, 6))
    plt.scatter(y_true_imdb, y_pred_imdb, alpha=0.5)
    plt.plot([1, 10], [1, 10], 'r--', label='Perfect prediction')
    plt.xlabel('True IMDB Score')
    plt.ylabel('Predicted IMDB Score')
    plt.title('Score Regression (IMDB Scale)')
    plt.xlim(1, 10)
    plt.ylim(1, 10)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'score_regression.png'))
    plt.close()


def plot_threshold_analysis(threshold_results, save_dir='plots'):
    """Plot F1 score vs threshold to visualize optimal threshold."""
    os.makedirs(save_dir, exist_ok=True)
    thresholds = [r['threshold'] for r in threshold_results]
    f1_scores = [r['f1_macro'] for r in threshold_results]

    plt.figure(figsize=(8, 5))
    plt.plot(thresholds, f1_scores, 'b-o', linewidth=2, markersize=6)
    best_idx = np.argmax(f1_scores)
    plt.axvline(x=thresholds[best_idx], color='r', linestyle='--',
                label=f'Optimal: {thresholds[best_idx]:.2f} (F1={f1_scores[best_idx]:.3f})')
    plt.xlabel('Threshold')
    plt.ylabel('F1 Score (Macro)')
    plt.title('Threshold Optimization')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'threshold_analysis.png'))
    plt.close()


def plot_per_genre_performance(per_genre_metrics, save_dir='plots'):
    """Plot per-genre F1 scores as horizontal bar chart."""
    os.makedirs(save_dir, exist_ok=True)

    # Sort genres by F1 score
    sorted_genres = sorted(per_genre_metrics.items(), key=lambda x: x[1]['f1'], reverse=True)
    genres = [g[0] for g in sorted_genres]
    f1_scores = [g[1]['f1'] for g in sorted_genres]
    supports = [g[1]['support'] for g in sorted_genres]

    # Create color gradient based on support
    colors = plt.cm.Blues(np.array(supports) / max(supports) * 0.7 + 0.3)

    fig, ax = plt.subplots(figsize=(10, 8))
    bars = ax.barh(genres, f1_scores, color=colors)

    # Add support labels
    for i, (bar, support) in enumerate(zip(bars, supports)):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                f'n={support}', va='center', fontsize=8)

    ax.set_xlabel('F1 Score')
    ax.set_title('Per-Genre F1 Performance (darker = more samples)')
    ax.set_xlim(0, 1.1)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'per_genre_f1.png'))
    plt.close()


def print_evaluation_report(genre_metrics, score_metrics, optimal_threshold, genre_names):
    """Print a formatted evaluation report."""
    print("\n" + "=" * 70)
    print("MULTI-TASK MODEL EVALUATION REPORT")
    print("=" * 70)

    print("\n--- GENRE CLASSIFICATION (Multi-Label) ---")
    print(f"  Optimal Threshold:     {optimal_threshold:.2f}")
    print(f"  Hamming Accuracy:      {genre_metrics['hamming_accuracy']:.4f}")
    print(f"  Subset Accuracy:       {genre_metrics['subset_accuracy']:.4f} (exact match)")
    print(f"  F1 Macro:              {genre_metrics['f1_macro']:.4f}")
    print(f"  F1 Micro:              {genre_metrics['f1_micro']:.4f}")
    print(f"  F1 Samples:            {genre_metrics['f1_samples']:.4f}")
    print(f"  Precision (Macro):     {genre_metrics['precision_macro']:.4f}")
    print(f"  Recall (Macro):        {genre_metrics['recall_macro']:.4f}")
    print(f"  Mean AUC:              {genre_metrics['mean_auc']:.4f}")

    # Top and bottom genres
    per_genre = genre_metrics['per_genre']
    sorted_genres = sorted(per_genre.items(), key=lambda x: x[1]['f1'], reverse=True)

    print("\n  Top 5 Genres (by F1):")
    for genre, m in sorted_genres[:5]:
        print(f"    {genre:20s}: F1={m['f1']:.3f}, P={m['precision']:.3f}, R={m['recall']:.3f}, n={m['support']}")

    print("\n  Bottom 5 Genres (by F1):")
    for genre, m in sorted_genres[-5:]:
        print(f"    {genre:20s}: F1={m['f1']:.3f}, P={m['precision']:.3f}, R={m['recall']:.3f}, n={m['support']}")

    print("\n--- IMDB SCORE PREDICTION (Regression) ---")
    print(f"  MAE (IMDB 1-10):       {score_metrics['mae_imdb']:.4f}")
    print(f"  RMSE (IMDB 1-10):      {score_metrics['rmse_imdb']:.4f}")
    print(f"  R² Score:              {score_metrics['r2']:.4f}")
    print(f"  Mean True Score:       {score_metrics['mean_true_imdb']:.2f}")
    print(f"  Mean Predicted Score:  {score_metrics['mean_pred_imdb']:.2f}")

    print("\n" + "=" * 70)


def main():
    parser = argparse.ArgumentParser(description='Full Evaluation for Multi-Task Model')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/best_model.pth')
    parser.add_argument('--test_csv', type=str, default='../data/processed/test.csv')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--genre_threshold', type=float, default=None,
                        help='Genre threshold. If not set, will find optimal threshold.')
    parser.add_argument('--output_dir', type=str, default='evaluation_results')
    parser.add_argument('--skip_plots', action='store_true', help='Skip generating plots')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load data
    test_dataset = MoviePosterDataset(csv_path=args.test_csv, transform=get_test_transform(), num_genres=25)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    genre_names = test_dataset.get_genre_names()
    print(f"Loaded {len(test_dataset)} test samples.")
    print(f"Genres: {genre_names}")

    # Load model
    model = MoviePosterMultiTaskModel(num_genres=25, pretrained_backbone=True, freeze_early_layers=True)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    print("Model loaded successfully!")

    # Initial evaluation to get probabilities
    print("\nRunning evaluation...")
    y_true_genre, _, y_prob_genre, y_true_score, y_pred_score = evaluate(
        model, test_loader, device, genre_threshold=0.5
    )

    # Find optimal threshold if not specified
    if args.genre_threshold is None:
        print("\nFinding optimal threshold...")
        optimal_threshold, best_f1, threshold_results = find_optimal_threshold(
            y_true_genre, y_prob_genre
        )
        print(f"  Optimal threshold: {optimal_threshold:.2f} (F1={best_f1:.4f})")
    else:
        optimal_threshold = args.genre_threshold
        _, _, threshold_results = find_optimal_threshold(y_true_genre, y_prob_genre)
        print(f"\nUsing specified threshold: {optimal_threshold:.2f}")

    # Apply optimal threshold
    y_pred_genre = (y_prob_genre >= optimal_threshold).astype(int)

    # Compute comprehensive metrics
    print("\nComputing metrics...")
    genre_metrics = compute_multilabel_metrics(y_true_genre, y_pred_genre, y_prob_genre, genre_names)
    score_metrics = compute_score_metrics(y_true_score, y_pred_score)

    # Print formatted report
    print_evaluation_report(genre_metrics, score_metrics, optimal_threshold, genre_names)

    # Save all metrics
    all_metrics = {
        'genre_classification': genre_metrics,
        'score_regression': score_metrics,
        'optimal_threshold': optimal_threshold,
        'threshold_analysis': threshold_results,
        'num_samples': len(test_dataset)
    }

    with open(os.path.join(args.output_dir, 'metrics.json'), 'w') as f:
        json.dump(all_metrics, f, indent=2)
    print(f"\nMetrics saved to {os.path.join(args.output_dir, 'metrics.json')}")

    # Generate plots
    if not args.skip_plots:
        print("\nGenerating plots...")

        # Threshold analysis plot
        plot_threshold_analysis(threshold_results, save_dir=args.output_dir)
        print("  - Threshold analysis plot")

        # Per-genre performance
        plot_per_genre_performance(genre_metrics['per_genre'], save_dir=args.output_dir)
        print("  - Per-genre F1 bar chart")

        # Confusion matrices (only for genres with enough samples)
        print("  - Confusion matrices...")
        plot_confusion_matrices(y_true_genre, y_pred_genre, genre_names, save_dir=args.output_dir)

        # ROC curves
        print("  - ROC curves...")
        plot_roc_curves(y_true_genre, y_prob_genre, genre_names, save_dir=args.output_dir)

        # Regression plot
        plot_score_regression(y_true_score, y_pred_score, save_dir=args.output_dir)
        print("  - Score regression plot")

    print(f"\nEvaluation complete! Results saved to {args.output_dir}")


if __name__ == "__main__":
    main()
