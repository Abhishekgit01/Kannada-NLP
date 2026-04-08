"""
Tokenization and encoding utilities for Kannada NLP News Classification.

This module handles:
- Loading appropriate tokenizers for IndicBERT and MuRIL
- Tokenizing Kannada text with proper handling of special characters
- Creating PyTorch datasets for training
- Handling class imbalance through optional weighting
"""

import logging
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer, PreTrainedTokenizer
from datasets import Dataset as HFDataset

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import get_config

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class KannadaNewsDataset(Dataset):
    """
    PyTorch Dataset for Kannada news classification.
    
    This dataset wraps tokenized Kannada news articles and their labels
    for use with PyTorch DataLoader and HuggingFace Trainer.
    
    Attributes:
        encodings: Tokenized text encodings (input_ids, attention_mask).
        labels: Integer labels for each sample.
        texts: Original text samples (optional, for debugging).
    """
    
    def __init__(
        self,
        encodings: Dict[str, torch.Tensor],
        labels: List[int],
        texts: Optional[List[str]] = None
    ):
        """
        Initialize the dataset.
        
        Args:
            encodings: Dictionary containing 'input_ids' and 'attention_mask'.
            labels: List of integer labels.
            texts: Optional list of original texts for debugging.
        """
        self.encodings = encodings
        self.labels = labels
        self.texts = texts
    
    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        return len(self.labels)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a single sample by index.
        
        Args:
            idx: Index of the sample to retrieve.
        
        Returns:
            Dictionary with 'input_ids', 'attention_mask', and 'labels'.
        """
        item = {
            'input_ids': self.encodings['input_ids'][idx],
            'attention_mask': self.encodings['attention_mask'][idx],
            'labels': torch.tensor(self.labels[idx], dtype=torch.long)
        }
        return item
    
    def get_text(self, idx: int) -> Optional[str]:
        """
        Get the original text for a sample (if available).
        
        Args:
            idx: Index of the sample.
        
        Returns:
            Original text string, or None if not stored.
        """
        if self.texts is not None:
            return self.texts[idx]
        return None


def load_tokenizer(model_name: str) -> PreTrainedTokenizer:
    """
    Load the appropriate tokenizer for a given model.
    
    Args:
        model_name: HuggingFace model name (e.g., 'ai4bharat/indic-bert').
    
    Returns:
        PreTrainedTokenizer instance.
    
    Note:
        IndicBERT and MuRIL both use subword tokenization optimized for
        Indian languages, including Kannada script.
    """
    logger.info(f"Loading tokenizer for: {model_name}")
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    logger.info(f"Tokenizer loaded. Vocab size: {tokenizer.vocab_size}")
    logger.info(f"Special tokens: {tokenizer.all_special_tokens}")
    
    return tokenizer


def tokenize_dataset(
    dataset: HFDataset,
    tokenizer: PreTrainedTokenizer,
    max_length: int = 128,
    text_column: str = 'text',
    label_column: str = 'label',
    keep_text: bool = False
) -> KannadaNewsDataset:
    """
    Tokenize a HuggingFace dataset and convert to PyTorch Dataset.
    
    Args:
        dataset: HuggingFace Dataset with text and label columns.
        tokenizer: PreTrainedTokenizer to use.
        max_length: Maximum sequence length for truncation.
        text_column: Name of the text column in the dataset.
        label_column: Name of the label column in the dataset.
        keep_text: Whether to store original texts (for debugging).
    
    Returns:
        KannadaNewsDataset ready for training.
    """
    logger.info(f"Tokenizing dataset with max_length={max_length}")
    
    # Extract texts and labels - convert to Python lists
    texts = dataset[text_column]
    labels = dataset[label_column]
    
    # Convert to list if not already (handles Arrow arrays from HuggingFace datasets)
    if not isinstance(texts, list):
        texts = list(texts)
    if not isinstance(labels, list):
        labels = labels.tolist() if hasattr(labels, 'tolist') else list(labels)
    
    # Tokenize all texts
    logger.info(f"Tokenizing {len(texts)} samples...")
    
    encodings = tokenizer(
        texts,
        truncation=True,
        padding=True,
        max_length=max_length,
        return_tensors='pt'
    )
    
    logger.info(f"Tokenization complete. Input shape: {encodings['input_ids'].shape}")
    
    # Convert labels to list if needed
    if hasattr(labels, 'tolist'):
        labels = labels.tolist()
    
    # Create dataset
    pytorch_dataset = KannadaNewsDataset(
        encodings=encodings,
        labels=labels,
        texts=texts if keep_text else None
    )
    
    return pytorch_dataset


def compute_class_weights(
    labels: List[int],
    num_classes: int = 3
) -> torch.Tensor:
    """
    Compute class weights for handling imbalanced datasets.
    
    Uses inverse frequency weighting: weight = n_samples / (n_classes * n_samples_for_class)
    
    Args:
        labels: List of integer labels.
        num_classes: Total number of classes.
    
    Returns:
        Tensor of class weights.
    """
    logger.info("Computing class weights for imbalanced dataset handling")
    
    # Count samples per class
    label_counts = np.bincount(labels, minlength=num_classes)
    
    # Compute weights (inverse frequency)
    total_samples = len(labels)
    weights = total_samples / (num_classes * label_counts)
    
    # Normalize weights
    weights = weights / weights.sum() * num_classes
    
    logger.info(f"Class counts: {label_counts}")
    logger.info(f"Class weights: {weights}")
    
    return torch.tensor(weights, dtype=torch.float)


def prepare_datasets(
    dataset_dict,
    model_name: str = None,
    max_length: int = None
) -> Tuple[KannadaNewsDataset, KannadaNewsDataset, KannadaNewsDataset, PreTrainedTokenizer]:
    """
    Prepare train, validation, and test datasets for training.
    
    This is the main preprocessing function that:
    1. Loads the appropriate tokenizer
    2. Tokenizes all splits
    3. Returns ready-to-use PyTorch datasets
    
    Args:
        dataset_dict: HuggingFace DatasetDict with train/val/test splits.
        model_name: Model name for tokenizer. Uses config default if None.
        max_length: Max sequence length. Uses config default if None.
    
    Returns:
        Tuple of (train_dataset, val_dataset, test_dataset, tokenizer).
    """
    config = get_config()
    
    if model_name is None:
        model_name = config.model.model_name
    
    if max_length is None:
        max_length = config.training.max_seq_length
    
    logger.info("="*60)
    logger.info("Preparing datasets for training")
    logger.info("="*60)
    logger.info(f"Model: {model_name}")
    logger.info(f"Max sequence length: {max_length}")
    
    # Load tokenizer
    tokenizer = load_tokenizer(model_name)
    
    # Tokenize each split
    train_dataset = tokenize_dataset(
        dataset_dict['train'],
        tokenizer,
        max_length=max_length,
        keep_text=False  # Don't store text to save memory
    )
    
    val_dataset = tokenize_dataset(
        dataset_dict['validation'],
        tokenizer,
        max_length=max_length,
        keep_text=False
    )
    
    test_dataset = tokenize_dataset(
        dataset_dict['test'],
        tokenizer,
        max_length=max_length,
        keep_text=True  # Keep text for evaluation visualization
    )
    
    logger.info(f"Train dataset size: {len(train_dataset)}")
    logger.info(f"Validation dataset size: {len(val_dataset)}")
    logger.info(f"Test dataset size: {len(test_dataset)}")
    
    # Compute and log class weights
    train_labels = dataset_dict['train']['label']
    class_weights = compute_class_weights(train_labels)
    
    logger.info("="*60)
    logger.info("Dataset preparation complete!")
    logger.info("="*60)
    
    return train_dataset, val_dataset, test_dataset, tokenizer


def tokenize_single_text(
    text: str,
    tokenizer: PreTrainedTokenizer,
    max_length: int = 128
) -> Dict[str, torch.Tensor]:
    """
    Tokenize a single text string for inference.
    
    Args:
        text: Kannada text string to tokenize.
        tokenizer: PreTrainedTokenizer to use.
        max_length: Maximum sequence length.
    
    Returns:
        Dictionary with 'input_ids' and 'attention_mask' tensors.
    """
    encoding = tokenizer(
        text,
        truncation=True,
        padding='max_length',
        max_length=max_length,
        return_tensors='pt'
    )
    
    return encoding


def decode_tokens(
    input_ids: torch.Tensor,
    tokenizer: PreTrainedTokenizer
) -> str:
    """
    Decode token IDs back to text (for debugging).
    
    Args:
        input_ids: Tensor of token IDs.
        tokenizer: Tokenizer used for encoding.
    
    Returns:
        Decoded text string.
    """
    return tokenizer.decode(input_ids, skip_special_tokens=True)


def main():
    """Test function to verify preprocessing works correctly."""
    logger.info("Testing preprocessing pipeline...")
    
    from data.load_data import load_and_prepare_data
    
    # Load data
    dataset_dict = load_and_prepare_data()
    
    # Prepare datasets
    train_ds, val_ds, test_ds, tokenizer = prepare_datasets(dataset_dict)
    
    # Test a sample
    sample = train_ds[0]
    print("\n" + "="*60)
    print("Sample from training dataset:")
    print("="*60)
    print(f"Input IDs shape: {sample['input_ids'].shape}")
    print(f"Attention mask shape: {sample['attention_mask'].shape}")
    print(f"Label: {sample['labels'].item()}")
    print(f"Decoded text: {decode_tokens(sample['input_ids'], tokenizer)}")
    print("="*60)
    print("Preprocessing test completed successfully!")


if __name__ == "__main__":
    main()
