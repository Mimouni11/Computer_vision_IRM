"""
Evaluator for Multi-Task Model with plots
Computes detailed metrics on test set and generates images for reports
"""

import torch
import numpy as np
from sklearn.metrics import (
    classification_report,
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    multilabel_confusion_matrix,
    roc_curve,
    auc
)
from tqdm import tqdm
import json
import matplotlib.pyplot as plt
import seaborn as sns
import os


def sanitize_filename(name):
    """Replace characters that are invalid in filenames."""
    return name.replace('/', '_').replace('\\', '_').replace(':', '_').replace('-', '_')


class MultiTaskEvaluator:
    def __init__(self, model, test_loader, device='cuda', genre_names=None, output_dir='evaluation_outputs'):
        self.model = model.to(device)
        self.test_loader = test_loader
        self.device = device
        self.genre_names = genre_names or [f'Genre_{i}' for i in range(25)]
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    @torch.no_grad()
    def evaluate(self, genre_threshold=0.5):
        self.model.eval()

        all_genre_preds = []
        all_genre_probs = []
        all_genre_targets = []
        all_score_preds = []
        all_score_targets = []

        print("Running evaluation...")
        for images, genres, scores in tqdm(self.test_loader):
            images = images.to(self.device)
            # Model already applies sigmoid internally in GenreHead
            genre_probs, score_pred = self.model(images)

            genre_probs_np = genre_probs.cpu().numpy()
            genre_preds_np = (genre_probs_np >= genre_threshold).astype(int)
            score_pred_np = score_pred.cpu().numpy()
            genres_np = genres.numpy()
            scores_np = scores.numpy()

            all_genre_probs.append(genre_probs_np)
            all_genre_preds.append(genre_preds_np)
            all_genre_targets.append(genres_np)
            all_score_preds.append(score_pred_np)
            all_score_targets.append(scores_np)

        genre_probs = np.vstack(all_genre_probs)
        genre_preds = np.vstack(all_genre_preds)
        genre_targets = np.vstack(all_genre_targets)
        score_preds = np.vstack(all_score_preds).flatten()
        score_targets = np.vstack(all_score_targets).flatten()

        print(f"\nComputing metrics on {len(genre_targets)} samples...")

        genre_metrics = self._compute_genre_metrics(genre_preds, genre_targets, genre_probs)
        score_metrics = self._compute_score_metrics(score_preds, score_targets)

        results = {
            'genre_metrics': genre_metrics,
            'score_metrics': score_metrics,
            'num_samples': len(genre_targets)
        }

        # Generate plots
        self._generate_genre_confusion_matrices(genre_preds, genre_targets)
        self._generate_genre_roc_curves(genre_targets, genre_probs)
        self._generate_score_regression_plot(score_targets, score_preds)

        return results

    def _compute_genre_metrics(self, preds, targets, probs):
        f1_macro = f1_score(targets, preds, average='macro', zero_division=0)
        f1_micro = f1_score(targets, preds, average='micro', zero_division=0)
        per_genre_f1 = f1_score(targets, preds, average=None, zero_division=0)
        exact_match = accuracy_score(targets, preds)
        hamming_acc = np.mean(targets == preds)

        return {
            'f1_macro': float(f1_macro),
            'f1_micro': float(f1_micro),
            'exact_match_accuracy': float(exact_match),
            'hamming_accuracy': float(hamming_acc),
            'per_genre_f1': {self.genre_names[i]: float(per_genre_f1[i]) for i in range(len(self.genre_names))}
        }

    def _compute_score_metrics(self, preds, targets):
        preds_imdb = preds * 10.0
        targets_imdb = targets * 10.0

        mae_norm = mean_absolute_error(targets, preds)
        rmse_norm = np.sqrt(mean_squared_error(targets, preds))
        r2_norm = r2_score(targets, preds)

        mae_imdb = mean_absolute_error(targets_imdb, preds_imdb)
        rmse_imdb = np.sqrt(mean_squared_error(targets_imdb, preds_imdb))
        r2_imdb = r2_score(targets_imdb, preds_imdb)

        return {
            'mae_normalized': float(mae_norm),
            'rmse_normalized': float(rmse_norm),
            'r2_normalized': float(r2_norm),
            'mae_imdb': float(mae_imdb),
            'rmse_imdb': float(rmse_imdb),
            'r2_imdb': float(r2_imdb),
            'mean_prediction_imdb': float(preds_imdb.mean()),
            'mean_target_imdb': float(targets_imdb.mean())
        }

    def print_results(self, results):
        print("\n" + "=" * 60)
        print("EVALUATION RESULTS")
        print("=" * 60)

        print(f"\nDataset: {results['num_samples']} samples")

        gm = results['genre_metrics']
        print("\nGENRE CLASSIFICATION METRICS")
        print(f"F1 Score (Macro):        {gm['f1_macro']:.4f}")
        print(f"F1 Score (Micro):        {gm['f1_micro']:.4f}")
        print(f"Exact Match Accuracy:    {gm['exact_match_accuracy']:.4f}")
        print(f"Hamming Accuracy:        {gm['hamming_accuracy']:.4f}")

        sorted_genres = sorted(gm['per_genre_f1'].items(), key=lambda x: x[1], reverse=True)
        print("\nTop 5 Best Genres (F1):")
        for genre, f1 in sorted_genres[:5]:
            print(f"  {genre:20s}: {f1:.4f}")
        print("\nTop 5 Worst Genres (F1):")
        for genre, f1 in sorted_genres[-5:]:
            print(f"  {genre:20s}: {f1:.4f}")

        sm = results['score_metrics']
        print("\nIMDB SCORE PREDICTION METRICS")
        print(f"MAE (IMDB 1-10):         {sm['mae_imdb']:.4f}")
        print(f"RMSE (IMDB 1-10):        {sm['rmse_imdb']:.4f}")
        print(f"R² Score:                {sm['r2_imdb']:.4f}")
        print(f"Mean Prediction:         {sm['mean_prediction_imdb']:.2f}")
        print(f"Mean Target:             {sm['mean_target_imdb']:.2f}")

    def save_results(self, results, save_path='evaluation_results.json'):
        with open(save_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\n✅ Results saved to: {save_path}")

    # ========== PLOTTING FUNCTIONS ==========

    def _generate_genre_confusion_matrices(self, preds, targets):
        mcm = multilabel_confusion_matrix(targets, preds)
        for i, genre in enumerate(self.genre_names):
            tn, fp, fn, tp = mcm[i].ravel()
            plt.figure(figsize=(4,4))
            sns.heatmap(mcm[i], annot=True, fmt='d', cmap='Blues', xticklabels=['Pred 0','Pred 1'], yticklabels=['True 0','True 1'])
            plt.title(f'Confusion Matrix: {genre}')
            safe_name = sanitize_filename(genre)
            plt.savefig(os.path.join(self.output_dir, f'conf_matrix_{safe_name}.png'))
            plt.close()

    def _generate_genre_roc_curves(self, targets, probs):
        for i, genre in enumerate(self.genre_names):
            fpr, tpr, _ = roc_curve(targets[:, i], probs[:, i])
            roc_auc = auc(fpr, tpr)
            plt.figure(figsize=(5,5))
            plt.plot(fpr, tpr, label=f'AUC = {roc_auc:.2f}')
            plt.plot([0,1], [0,1], linestyle='--', color='gray')
            plt.title(f'ROC Curve: {genre}')
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.legend(loc='lower right')
            safe_name = sanitize_filename(genre)
            plt.savefig(os.path.join(self.output_dir, f'roc_curve_{safe_name}.png'))
            plt.close()

    def _generate_score_regression_plot(self, targets, preds):
        plt.figure(figsize=(6,6))
        plt.scatter(targets*10, preds*10, alpha=0.5)
        plt.plot([0,10],[0,10], 'r--')
        plt.xlabel('True IMDB Score')
        plt.ylabel('Predicted IMDB Score')
        plt.title('IMDB Score Prediction')
        plt.savefig(os.path.join(self.output_dir, 'score_regression.png'))
        plt.close()
