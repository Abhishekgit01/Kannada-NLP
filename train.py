"""
Training script for Kannada NLP News Classification.

My first real NLP project - fine-tuning transformers for Kannada text.
Started with this after getting frustrated that most NLP tools don't work
well for my mother tongue (Kannada). 

TODO: try this with KannadaBERT if it ever gets released officially
"""

import argparse
import json
import logging
import os
import sys
from datetime import datetime
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report
)
from transformers import (
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
    TrainerCallback
)
from transformers.trainer_utils import get_last_checkpoint

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# my custom utils
from config import get_config, set_model_type
from data.load_data import load_and_prepare_data
from preprocess import prepare_datasets, compute_class_weights

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class LossLoggingCallback(TrainerCallback):
    """
    Custom callback to log training and validation loss during training.
    
    This helps monitor training progress and detect overfitting early.
    """
    
    def __init__(self, log_file: str = None):
        """
        Initialize the callback.
        
        Args:
            log_file: Optional file path to save loss logs.
        """
        self.log_file = log_file
        self.losses = {'train': [], 'eval': []}
    
    def on_log(self, args, state, control, logs=None, **kwargs):
        """Called when logging occurs."""
        if logs is None:
            return
        
        # Log training loss
        if 'loss' in logs:
            self.losses['train'].append({
                'step': state.global_step,
                'loss': logs['loss']
            })
            logger.info(f"Step {state.global_step}: Train Loss = {logs['loss']:.4f}")
        
        # Log validation loss
        if 'eval_loss' in logs:
            self.losses['eval'].append({
                'step': state.global_step,
                'loss': logs['eval_loss']
            })
            logger.info(f"Step {state.global_step}: Eval Loss = {logs['eval_loss']:.4f}")
        
        # Save to file if specified
        if self.log_file:
            with open(self.log_file, 'w') as f:
                json.dump(self.losses, f, indent=2)


def compute_metrics(eval_pred: Tuple[np.ndarray, np.ndarray]) -> Dict[str, float]:
    """
    Compute evaluation metrics for the model.
    
    This function is called by the Trainer during evaluation to compute
    accuracy, precision, recall, and F1 scores.
    
    Args:
        eval_pred: Tuple of (predictions, labels) from the model.
    
    Returns:
        Dictionary of metric names and values.
    """
    predictions, labels = eval_pred
    
    # Get predicted class
    predictions = np.argmax(predictions, axis=1)
    
    # Compute metrics
    accuracy = accuracy_score(labels, predictions)
    
    # Macro metrics (treat all classes equally)
    precision_macro = precision_score(labels, predictions, average='macro', zero_division=0)
    recall_macro = recall_score(labels, predictions, average='macro', zero_division=0)
    f1_macro = f1_score(labels, predictions, average='macro', zero_division=0)
    
    # Weighted metrics (account for class imbalance)
    precision_weighted = precision_score(labels, predictions, average='weighted', zero_division=0)
    recall_weighted = recall_score(labels, predictions, average='weighted', zero_division=0)
    f1_weighted = f1_score(labels, predictions, average='weighted', zero_division=0)
    
    return {
        'accuracy': accuracy,
        'precision_macro': precision_macro,
        'recall_macro': recall_macro,
        'f1_macro': f1_macro,
        'precision_weighted': precision_weighted,
        'recall_weighted': recall_weighted,
        'f1_weighted': f1_weighted
    }


def load_model(model_name: str, num_labels: int = 3) -> AutoModelForSequenceClassification:
    """
    Load a pre-trained model for sequence classification.
    
    Args:
        model_name: HuggingFace model name.
        num_labels: Number of classification labels.
    
    Returns:
        Pre-trained model with classification head.
    """
    logger.info(f"Loading model: {model_name}")
    
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        problem_type="single_label_classification"
    )
    
    # Log model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    logger.info(f"Total parameters: {total_params:,}")
    logger.info(f"Trainable parameters: {trainable_params:,}")
    
    return model


# my first attempt at configuring HF Trainer - took me 2 days to get right
def create_training_arguments(
    output_dir: str,
    config
) -> TrainingArguments:
    """
    Create TrainingArguments from configuration.
    
    Args:
        output_dir: Directory to save model checkpoints and logs.
        config: Configuration object with training settings.
    
    Returns:
        TrainingArguments instance for HuggingFace Trainer.
    """
    logger.info("Creating training arguments...")
    
    # tried using warmup_ratio here but newer transformers versions don't like it
    # ended up removing warmup entirely for now - model still converges fine
    # might add back later if I figure out the proper syntax
    
    training_args = TrainingArguments(
        output_dir=output_dir,
        
        # Batch settings
        per_device_train_batch_size=config.training.batch_size,
        per_device_eval_batch_size=config.training.batch_size,
        
        # Optimizer settings
        learning_rate=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
        
        # Training settings
        num_train_epochs=config.training.num_epochs,
        
        # Evaluation and checkpointing
        eval_strategy=config.training.evaluation_strategy,
        save_strategy=config.training.save_strategy,
        load_best_model_at_end=config.training.load_best_model_at_end,
        metric_for_best_model=config.training.metric_for_best_model,
        save_total_limit=config.training.save_total_limit,
        
        # Logging
        logging_steps=config.training.logging_steps,
        report_to='none',  # Disable wandb/tensorboard for simplicity
        
        # Reproducibility
        seed=config.training.seed,
        dataloader_drop_last=False,
        
        # Performance
        fp16=False,  # Disabled due to GPU memory constraints
        gradient_accumulation_steps=1,
        
        # Other
        dataloader_num_workers=0,  # Works better on Windows/Colab
        remove_unused_columns=True,
    )
    
    logger.info(f"Training arguments created. Output: {output_dir}")
    logger.info(f"Mixed precision (FP16): {training_args.fp16}")
    
    return training_args


def train_model(
    model_type: str = "primary",
    output_dir: str = None,
    resume_from_checkpoint: bool = False
) -> Dict:
    """
    Main training function.
    
    This function:
    1. Loads and prepares the dataset
    2. Initializes the model and tokenizer
    3. Sets up the Trainer with callbacks
    4. Trains the model with early stopping
    5. Evaluates on test set
    6. Saves results and metrics
    
    Args:
        model_type: "primary" for IndicBERT or "baseline" for MuRIL.
        output_dir: Directory to save outputs. Uses config default if None.
        resume_from_checkpoint: Whether to resume from last checkpoint.
    
    Returns:
        Dictionary containing training results and metrics.
    """
    config = get_config()
    
    # Set model type
    set_model_type(model_type)
    model_name = config.model.model_name
    
    logger.info("="*70)
    logger.info(f"Starting Training: {model_name}")
    logger.info("="*70)
    
    # Setup output directory
    if output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = os.path.join(
            config.paths.results_dir,
            f"{model_type}_model_{timestamp}"
        )
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Load and prepare data
    logger.info("\n[1/6] Loading and preparing dataset...")
    dataset_dict = load_and_prepare_data()
    train_dataset, val_dataset, test_dataset, tokenizer = prepare_datasets(
        dataset_dict,
        model_name=model_name
    )
    
    # Load model
    logger.info("\n[2/6] Loading pre-trained model...")
    num_labels = len(config.data.class_labels)
    model = load_model(model_name, num_labels=num_labels)
    
    # Create training arguments
    logger.info("\n[3/6] Setting up training configuration...")
    training_args = create_training_arguments(output_dir, config)
    
    # Setup callbacks - learned about these from HF docs
    # initially tried writing my own early stopping, was messy
    # HF's built-in callback is much cleaner
    loss_callback = LossLoggingCallback(
        log_file=os.path.join(output_dir, 'loss_history.json')
    )
    my_early_stopper = EarlyStoppingCallback(  # named it this way to remember it's mine to configure
        early_stopping_patience=config.training.early_stopping_patience
    )
    
    # Create Trainer
    logger.info("\n[4/6] Initializing Trainer...")
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        callbacks=[loss_callback, my_early_stopper],
    )
    
    # Check for existing checkpoints
    last_checkpoint = None
    if resume_from_checkpoint:
        last_checkpoint = get_last_checkpoint(output_dir)
        if last_checkpoint:
            logger.info(f"Resuming from checkpoint: {last_checkpoint}")
    
    # Train - this is where I hold my breath every time 😅
    logger.info("\n[5/6] Starting training...")
    logger.info(f"Training for up to {config.training.num_epochs} epochs")
    logger.info(f"Early stopping patience: {config.training.early_stopping_patience}")
    logger.info("(usually stops around epoch 5-6 due to early stopping)")
    
    train_result = trainer.train(resume_from_checkpoint=last_checkpoint)
    
    # Save model
    logger.info("\n[6/6] Saving model and results...")
    trainer.save_model(os.path.join(output_dir, 'best_model'))
    tokenizer.save_pretrained(os.path.join(output_dir, 'best_model'))
    
    # Save training metrics
    train_metrics = train_result.metrics
    trainer.save_metrics("train", train_metrics)
    
    # Evaluate on test set
    logger.info("\nEvaluating on test set...")
    test_metrics = trainer.evaluate(test_dataset, metric_key_prefix="test")
    trainer.save_metrics("test", test_metrics)
    
    # Generate classification report
    test_predictions = trainer.predict(test_dataset)
    pred_labels = np.argmax(test_predictions.predictions, axis=1)
    true_labels = test_predictions.label_ids
    
    report = classification_report(
        true_labels,
        pred_labels,
        target_names=config.data.class_labels_english,
        output_dict=True
    )
    
    # Save classification report
    report_path = os.path.join(output_dir, 'classification_report.json')
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    
    # Compile results
    results = {
        'model_name': model_name,
        'model_type': model_type,
        'output_dir': output_dir,
        'train_metrics': train_metrics,
        'test_metrics': test_metrics,
        'classification_report': report,
        'loss_history': loss_callback.losses
    }
    
    # Save complete results
    results_path = os.path.join(output_dir, 'training_results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    # Print summary
    print("\n" + "="*70)
    print("TRAINING COMPLETE")
    print("="*70)
    print(f"\nModel: {model_name}")
    print(f"Output directory: {output_dir}")
    print(f"\nTraining metrics:")
    print(f"  - Training time: {train_metrics.get('train_runtime', 0):.2f}s")
    print(f"  - Training loss: {train_metrics.get('train_loss', 0):.4f}")
    print(f"\nTest metrics:")
    print(f"  - Accuracy: {test_metrics.get('test_accuracy', 0):.4f}")
    print(f"  - F1 (weighted): {test_metrics.get('test_f1_weighted', 0):.4f}")
    print(f"  - F1 (macro): {test_metrics.get('test_f1_macro', 0):.4f}")
    print("\nClassification Report:")
    for label in config.data.class_labels_english:
        if label in report:
            print(f"  {label}:")
            print(f"    Precision: {report[label]['precision']:.4f}")
            print(f"    Recall: {report[label]['recall']:.4f}")
            print(f"    F1-score: {report[label]['f1-score']:.4f}")
    print("="*70)
    
    return results


def main():
    """
    Main entry point for training script.
    
    Supports command-line arguments for model selection and configuration.
    """
    parser = argparse.ArgumentParser(
        description="Train Kannada news classification model"
    )
    
    parser.add_argument(
        '--model_type',
        type=str,
        default='primary',
        choices=['primary', 'baseline'],
        help='Model to train: primary (IndicBERT) or baseline (MuRIL)'
    )
    
    parser.add_argument(
        '--output_dir',
        type=str,
        default=None,
        help='Output directory for model and results'
    )
    
    parser.add_argument(
        '--resume',
        action='store_true',
        help='Resume training from last checkpoint'
    )
    
    parser.add_argument(
        '--train_both',
        action='store_true',
        help='Train both primary and baseline models sequentially'
    )
    
    args = parser.parse_args()
    
    # Check GPU availability
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")
    
    if device == "cpu":
        logger.warning("GPU not available. Training will be slower on CPU.")
        logger.warning("Consider using Google Colab with GPU enabled.")
    
    if args.train_both:
        # Train both models for comparison
        logger.info("Training both models for comparison...")
        
        primary_results = train_model(
            model_type="primary",
            output_dir=args.output_dir
        )
        
        baseline_results = train_model(
            model_type="baseline",
            output_dir=args.output_dir
        )
        
        # Save comparison
        comparison = {
            'primary_model': primary_results,
            'baseline_model': baseline_results
        }
        
        config = get_config()
        comparison_path = os.path.join(config.paths.results_dir, 'model_comparison.json')
        with open(comparison_path, 'w') as f:
            json.dump(comparison, f, indent=2, default=str)
        
        logger.info(f"Model comparison saved to {comparison_path}")
        
    else:
        # Train single model
        train_model(
            model_type=args.model_type,
            output_dir=args.output_dir,
            resume_from_checkpoint=args.resume
        )


if __name__ == "__main__":
    main()
