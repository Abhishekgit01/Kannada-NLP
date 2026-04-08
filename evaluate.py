"""
Evaluation and visualization utilities for Kannada NLP News Classification.

This module provides comprehensive evaluation including:
- Metrics computation (accuracy, precision, recall, F1)
- Confusion matrix visualization with Kannada labels
- Training/validation loss curves
- Model comparison tables (IndicBERT vs MuRIL)
- Detailed classification reports
"""

import json
import logging
import os
import sys
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score
)
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import get_config
from preprocess import prepare_datasets
from data.load_data import load_and_prepare_data

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Set style for plots
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")


def setup_kannada_font() -> str:
    """
    Setup font for displaying Kannada text in plots.
    
    Returns:
        Name of the font to use for Kannada text rendering.
    """
    kannada_fonts = [
        'Noto Sans Kannada',
        'Noto Sans Kannada UI',
        'Lohit Kannada',
        'Kedage',
        'Tunga',
        'Arial Unicode MS'
    ]
    
    available_fonts = [f.name for f in fm.fontManager.ttflist]
    
    for font_name in kannada_fonts:
        if font_name in available_fonts:
            logger.info(f"Using Kannada font: {font_name}")
            return font_name
    
    logger.warning("No Kannada font found, using default")
    return 'DejaVu Sans'


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_labels: List[str],
    class_labels_english: List[str],
    save_path: str,
    title: str = "Confusion Matrix"
) -> None:
    """
    Plot and save confusion matrix as a heatmap with Kannada labels.
    
    Args:
        y_true: True labels.
        y_pred: Predicted labels.
        class_labels: List of Kannada class labels.
        class_labels_english: List of English class labels.
        save_path: Path to save the plot.
        title: Title for the plot.
    """
    font_name = setup_kannada_font()
    
    # Compute confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    
    # Normalize to percentages
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
    
    # Create figure
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Create heatmap
    sns.heatmap(
        cm_normalized,
        annot=True,
        fmt='.1f',
        cmap='Blues',
        xticklabels=class_labels_english,
        yticklabels=[f"{k} ({e})" for k, e in zip(class_labels, class_labels_english)],
        ax=ax,
        cbar_kws={'label': 'Percentage (%)'},
        annot_kws={'size': 12}
    )
    
    # Add raw counts as secondary annotation
    for i in range(len(class_labels)):
        for j in range(len(class_labels)):
            ax.text(
                j + 0.5, i + 0.7,
                f'({cm[i, j]})',
                ha='center', va='center',
                fontsize=10, color='gray'
            )
    
    # Labels and title
    ax.set_xlabel('Predicted Label', fontsize=14)
    ax.set_ylabel('True Label', fontsize=14)
    ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
    
    # Set tick labels with Kannada font
    ax.set_yticklabels(
        [f"{k} ({e})" for k, e in zip(class_labels, class_labels_english)],
        fontname=font_name,
        fontsize=11
    )
    ax.set_xticklabels(class_labels_english, fontsize=11, rotation=45, ha='right')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Confusion matrix saved to {save_path}")


def plot_loss_curves(
    loss_history: Dict[str, List[Dict]],
    save_path: str,
    title: str = "Training and Validation Loss"
) -> None:
    """
    Plot training vs validation loss curves.
    
    Args:
        loss_history: Dictionary with 'train' and 'eval' loss lists.
        save_path: Path to save the plot.
        title: Title for the plot.
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Plot training loss
    if loss_history.get('train'):
        train_steps = [x['step'] for x in loss_history['train']]
        train_losses = [x['loss'] for x in loss_history['train']]
        ax.plot(train_steps, train_losses, 'b-', label='Training Loss', linewidth=2)
    
    # Plot validation loss
    if loss_history.get('eval'):
        eval_steps = [x['step'] for x in loss_history['eval']]
        eval_losses = [x['loss'] for x in loss_history['eval']]
        ax.plot(eval_steps, eval_losses, 'r-', label='Validation Loss', linewidth=2)
    
    ax.set_xlabel('Training Steps', fontsize=14)
    ax.set_ylabel('Loss', fontsize=14)
    ax.set_title(title, fontsize=16, fontweight='bold')
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    
    # Add annotation for best validation loss
    if loss_history.get('eval'):
        min_loss_idx = np.argmin([x['loss'] for x in loss_history['eval']])
        best_step = loss_history['eval'][min_loss_idx]['step']
        best_loss = loss_history['eval'][min_loss_idx]['loss']
        
        ax.axvline(x=best_step, color='green', linestyle='--', alpha=0.7)
        ax.annotate(
            f'Best: {best_loss:.4f}',
            xy=(best_step, best_loss),
            xytext=(best_step + 50, best_loss + 0.1),
            fontsize=11,
            color='green',
            arrowprops=dict(arrowstyle='->', color='green')
        )
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Loss curves saved to {save_path}")


def create_comparison_table(
    primary_metrics: Dict,
    baseline_metrics: Dict,
    save_path: str
) -> pd.DataFrame:
    """
    Create a comparison table between IndicBERT and MuRIL results.
    
    Args:
        primary_metrics: Metrics dictionary for IndicBERT.
        baseline_metrics: Metrics dictionary for MuRIL.
        save_path: Path to save the comparison table.
    
    Returns:
        DataFrame containing the comparison.
    """
    # Define metrics to compare
    metrics_to_compare = [
        ('Accuracy', 'test_accuracy'),
        ('F1 (Weighted)', 'test_f1_weighted'),
        ('F1 (Macro)', 'test_f1_macro'),
        ('Precision (Weighted)', 'test_precision_weighted'),
        ('Recall (Weighted)', 'test_recall_weighted'),
    ]
    
    comparison_data = []
    
    for metric_name, metric_key in metrics_to_compare:
        primary_value = primary_metrics.get(metric_key, 0)
        baseline_value = baseline_metrics.get(metric_key, 0)
        
        # Determine winner
        if primary_value > baseline_value:
            winner = "IndicBERT"
        elif baseline_value > primary_value:
            winner = "MuRIL"
        else:
            winner = "Tie"
        
        comparison_data.append({
            'Metric': metric_name,
            'IndicBERT': f"{primary_value:.4f}",
            'MuRIL': f"{baseline_value:.4f}",
            'Difference': f"{abs(primary_value - baseline_value):.4f}",
            'Better': winner
        })
    
    df = pd.DataFrame(comparison_data)
    
    # Save as CSV
    df.to_csv(save_path, index=False)
    
    # Also save as formatted table image
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.axis('off')
    
    # Create table
    table = ax.table(
        cellText=df.values,
        colLabels=df.columns,
        loc='center',
        cellLoc='center',
        colColours=['#4ECDC4'] * len(df.columns)
    )
    
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.2, 1.8)
    
    # Style header
    for i in range(len(df.columns)):
        table[(0, i)].set_text_props(fontweight='bold', color='white')
    
    # Highlight winning values
    for i, row in enumerate(df.values):
        winner = row[4]
        if winner == "IndicBERT":
            table[(i + 1, 1)].set_facecolor('#90EE90')  # Light green
        elif winner == "MuRIL":
            table[(i + 1, 2)].set_facecolor('#90EE90')
    
    plt.title('Model Comparison: IndicBERT vs MuRIL', fontsize=14, fontweight='bold', pad=20)
    
    img_path = save_path.replace('.csv', '.png')
    plt.savefig(img_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Comparison table saved to {save_path}")
    
    return df


def evaluate_model(
    model_path: str,
    model_type: str = "primary"
) -> Dict:
    """
    Evaluate a trained model on the test set.
    
    Args:
        model_path: Path to the saved model directory.
        model_type: "primary" or "baseline".
    
    Returns:
        Dictionary containing evaluation results.
    """
    config = get_config()
    
    logger.info(f"Evaluating model from: {model_path}")
    
    # Load model and tokenizer
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    
    # Move to GPU if available
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    
    # Load test data
    dataset_dict = load_and_prepare_data()
    _, _, test_dataset, _ = prepare_datasets(
        dataset_dict,
        model_name=config.model.model_name if model_type == "primary" else config.model.baseline_model_name
    )
    
    # Create trainer for evaluation
    training_args = type('obj', (object,), {
        'per_device_eval_batch_size': config.training.batch_size,
        'output_dir': model_path,
        'fp16': torch.cuda.is_available()
    })()
    
    trainer = Trainer(
        model=model,
        args=training_args,
        compute_metrics=lambda x: {
            'accuracy': accuracy_score(x[1], np.argmax(x[0], axis=1)),
            'f1_weighted': f1_score(x[1], np.argmax(x[0], axis=1), average='weighted'),
            'f1_macro': f1_score(x[1], np.argmax(x[0], axis=1), average='macro'),
        }
    )
    
    # Get predictions
    predictions = trainer.predict(test_dataset)
    pred_labels = np.argmax(predictions.predictions, axis=1)
    true_labels = predictions.label_ids
    
    # Compute detailed metrics
    metrics = {
        'accuracy': accuracy_score(true_labels, pred_labels),
        'f1_weighted': f1_score(true_labels, pred_labels, average='weighted'),
        'f1_macro': f1_score(true_labels, pred_labels, average='macro'),
        'precision_weighted': precision_score(true_labels, pred_labels, average='weighted'),
        'recall_weighted': recall_score(true_labels, pred_labels, average='weighted'),
    }
    
    # Classification report
    report = classification_report(
        true_labels,
        pred_labels,
        target_names=config.data.class_labels_english,
        output_dict=True
    )
    
    return {
        'metrics': metrics,
        'classification_report': report,
        'predictions': pred_labels,
        'true_labels': true_labels,
        'model_type': model_type
    }


def generate_full_evaluation(
    primary_results_path: str,
    baseline_results_path: str,
    output_dir: str = None
) -> Dict:
    """
    Generate comprehensive evaluation with all visualizations and comparisons.
    
    Args:
        primary_results_path: Path to primary model training results.
        baseline_results_path: Path to baseline model training results.
        output_dir: Directory to save evaluation outputs.
    
    Returns:
        Dictionary containing all evaluation results.
    """
    config = get_config()
    
    if output_dir is None:
        output_dir = config.paths.results_dir
    
    os.makedirs(output_dir, exist_ok=True)
    
    logger.info("="*60)
    logger.info("Generating Full Evaluation Report")
    logger.info("="*60)
    
    # Load training results
    with open(primary_results_path, 'r') as f:
        primary_results = json.load(f)
    
    with open(baseline_results_path, 'r') as f:
        baseline_results = json.load(f)
    
    # 1. Confusion Matrices
    logger.info("\n[1/4] Generating confusion matrices...")
    
    for model_results, model_name in [
        (primary_results, 'indicbert'),
        (baseline_results, 'muril')
    ]:
        # Get predictions and true labels
        true_labels = np.array(model_results.get('true_labels', []))
        pred_labels = np.array(model_results.get('predictions', []))
        
        if len(true_labels) > 0:
            plot_confusion_matrix(
                true_labels,
                pred_labels,
                config.data.class_labels,
                config.data.class_labels_english,
                os.path.join(output_dir, f'confusion_matrix_{model_name}.png'),
                title=f'Confusion Matrix - {model_name.upper()}'
            )
    
    # 2. Loss Curves
    logger.info("\n[2/4] Generating loss curves...")
    
    for model_results, model_name in [
        (primary_results, 'IndicBERT'),
        (baseline_results, 'MuRIL')
    ]:
        loss_history = model_results.get('loss_history', {})
        if loss_history:
            plot_loss_curves(
                loss_history,
                os.path.join(output_dir, f'loss_curves_{model_name.lower()}.png'),
                title=f'Training Progress - {model_name}'
            )
    
    # 3. Model Comparison
    logger.info("\n[3/4] Creating model comparison table...")
    
    primary_metrics = primary_results.get('test_metrics', {})
    baseline_metrics = baseline_results.get('test_metrics', {})
    
    comparison_df = create_comparison_table(
        primary_metrics,
        baseline_metrics,
        os.path.join(output_dir, 'model_comparison.csv')
    )
    
    # 4. Summary Report
    logger.info("\n[4/4] Generating summary report...")
    
    summary = {
        'primary_model': {
            'name': config.model.primary_model_name,
            'metrics': primary_metrics,
            'classification_report': primary_results.get('classification_report', {})
        },
        'baseline_model': {
            'name': config.model.baseline_model_name,
            'metrics': baseline_metrics,
            'classification_report': baseline_results.get('classification_report', {})
        },
        'comparison': comparison_df.to_dict('records')
    }
    
    # Save summary
    summary_path = os.path.join(output_dir, 'evaluation_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    
    # Print summary
    print("\n" + "="*70)
    print("EVALUATION SUMMARY")
    print("="*70)
    print("\n" + comparison_df.to_string(index=False))
    print("\n" + "="*70)
    print(f"Full evaluation saved to: {output_dir}")
    print("="*70)
    
    return summary


def main():
    """Main entry point for evaluation script."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Evaluate trained Kannada news classification models"
    )
    
    parser.add_argument(
        '--primary_results',
        type=str,
        default=None,
        help='Path to primary model training results JSON'
    )
    
    parser.add_argument(
        '--baseline_results',
        type=str,
        default=None,
        help='Path to baseline model training results JSON'
    )
    
    parser.add_argument(
        '--output_dir',
        type=str,
        default=None,
        help='Output directory for evaluation results'
    )
    
    parser.add_argument(
        '--model_path',
        type=str,
        default=None,
        help='Path to a single model to evaluate'
    )
    
    parser.add_argument(
        '--model_type',
        type=str,
        default='primary',
        choices=['primary', 'baseline'],
        help='Model type when evaluating single model'
    )
    
    args = parser.parse_args()
    
    config = get_config()
    
    if args.model_path:
        # Evaluate single model
        results = evaluate_model(args.model_path, args.model_type)
        
        # Save results
        output_dir = args.output_dir or config.paths.results_dir
        os.makedirs(output_dir, exist_ok=True)
        
        results_path = os.path.join(output_dir, f'{args.model_type}_evaluation.json')
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        print(f"\nEvaluation results saved to: {results_path}")
        
    elif args.primary_results and args.baseline_results:
        # Generate full comparison
        generate_full_evaluation(
            args.primary_results,
            args.baseline_results,
            args.output_dir
        )
    else:
        # Try to find results files automatically
        results_dir = config.paths.results_dir
        
        primary_files = [f for f in os.listdir(results_dir) 
                        if 'primary' in f and f.endswith('.json')]
        baseline_files = [f for f in os.listdir(results_dir) 
                         if 'baseline' in f and f.endswith('.json')]
        
        if primary_files and baseline_files:
            logger.info("Found training results, generating evaluation...")
            
            generate_full_evaluation(
                os.path.join(results_dir, primary_files[0]),
                os.path.join(results_dir, baseline_files[0]),
                args.output_dir
            )
        else:
            logger.error("No training results found. Please run train.py first.")
            logger.error("Or specify paths with --primary_results and --baseline_results")


if __name__ == "__main__":
    main()
