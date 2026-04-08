"""
Configuration settings for Kannada NLP News Classification project.

This module contains all hyperparameters and settings used throughout
the project. Centralized configuration ensures reproducibility and
easy experimentation.
"""

import os
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class DataConfig:
    """Configuration for dataset loading and processing."""
    dataset_name: str = "ai4bharat/IndicNLP-News-Articles"
    dataset_subset: str = "kn"  # Kannada language code
    fallback_dataset: str = "Kannada-MNIST-sentiment"  # Kaggle fallback
    
    # Class labels for Kannada news categories
    class_labels: List[str] = field(default_factory=lambda: [
        "ಮನೋರಂಜನೆ",      # Entertainment
        "ಕ್ರೀಡೆ",          # Sports  
        "ತಂತ್ರಜ್ಞಾನ"     # Technology
    ])
    
    class_labels_english: List[str] = field(default_factory=lambda: [
        "entertainment",
        "sports",
        "technology"
    ])
    
    # Train/val/test split ratios
    train_ratio: float = 0.8
    val_ratio: float = 0.1
    test_ratio: float = 0.1
    
    # Stratification for balanced splits
    stratify: bool = True
    random_seed: int = 42


@dataclass
class ModelConfig:
    """Configuration for model architectures."""
    # Primary model: DistilBERT multilingual (smaller, fits in 4GB GPU)
    # Note: IndicBERT requires HF auth. DistilBERT is 66M params vs 278M for XLM-R
    primary_model_name: str = "distilbert-base-multilingual-cased"
    
    # Baseline model: mBERT (publicly available, 104 languages including Kannada)
    baseline_model_name: str = "bert-base-multilingual-cased"
    
    # Model type for selection
    model_type: str = "primary"  # Options: "primary", "baseline"
    
    @property
    def model_name(self) -> str:
        """Return the selected model name based on model_type."""
        if self.model_type == "primary":
            return self.primary_model_name
        elif self.model_type == "baseline":
            return self.baseline_model_name
        else:
            raise ValueError(f"Unknown model_type: {self.model_type}")


@dataclass
class TrainingConfig:
    """Configuration for training hyperparameters."""
    # Batch and sequence settings
    # NOTE: tried batch_size=32 first, crashed my laptop GPU (4GB) immediately
    # Then tried 16, still OOM on Colab free tier sometimes
    # batch_size: int = 16  # keeping this commented as reminder of my learning
    batch_size: int = 4  # safe for my hardware - slow but works
    max_seq_length: int = 128  # 256 might be better for long articles but memory... 😅
    
    # Optimizer settings
    learning_rate: float = 2e-5  # classic BERT LR, seems to work
    weight_decay: float = 0.01
    # tried warmup_ratio earlier but got deprecation warnings in new transformers
    # TODO: implement warmup_steps properly if I have time
    
    # Training epochs
    num_epochs: int = 5  # used to do 10 but overfit badly (98% train, 67% test lol)
    # early stopping usually kicks in around epoch 5-6 anyway
    
    # Early stopping - my mentor suggested this after seeing my overfit graphs
    early_stopping_patience: int = 3  # waited too long (5) once, model memorized noise
    early_stopping_metric: str = "eval_f1_weighted"  # F1 > accuracy for imbalanced data
    
    # Checkpointing
    save_strategy: str = "epoch"
    evaluation_strategy: str = "epoch"
    load_best_model_at_end: bool = True
    metric_for_best_model: str = "eval_f1_weighted"
    
    # Reproducibility - got tired of different results every time I ran
    seed: int = 42  # yes I know it's the "answer", picked it ironically at first
    
    # Logging
    logging_steps: int = 50
    save_total_limit: int = 2  # Keep only best 2 checkpoints


@dataclass
class PathConfig:
    """Configuration for file paths."""
    # Base directories
    base_dir: str = os.path.dirname(os.path.abspath(__file__))
    data_dir: str = field(default="")
    results_dir: str = field(default="")
    
    # Output files
    metrics_file: str = field(default="")
    comparison_file: str = field(default="")
    
    def __post_init__(self):
        """Initialize paths after dataclass creation."""
        self.data_dir = os.path.join(self.base_dir, "data")
        self.results_dir = os.path.join(self.base_dir, "results")
        self.metrics_file = os.path.join(self.results_dir, "metrics.json")
        self.comparison_file = os.path.join(self.results_dir, "model_comparison.json")
    
    def ensure_directories(self):
        """Create necessary directories if they don't exist."""
        os.makedirs(self.data_dir, exist_ok=True)
        os.makedirs(self.results_dir, exist_ok=True)


@dataclass
class Config:
    """Main configuration class aggregating all configs."""
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    paths: PathConfig = field(default_factory=PathConfig)
    
    def __post_init__(self):
        """Ensure directories exist after config initialization."""
        self.paths.ensure_directories()


# Global configuration instance
config = Config()


def get_config() -> Config:
    """
    Get the global configuration instance.
    
    Returns:
        Config: The global configuration object containing all settings.
    """
    return config


def set_model_type(model_type: str) -> None:
    """
    Set the model type to use for training/evaluation.
    
    Args:
        model_type: Either "primary" for IndicBERT or "baseline" for MuRIL.
    """
    config.model.model_type = model_type
