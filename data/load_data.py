"""
Dataset loading and splitting utilities for Kannada NLP News Classification.

This module handles loading the IndicNLP News Article dataset from HuggingFace
with fallback options, and implements stratified train/validation/test splits.

Note on Kannada as a Low-Resource Language:
------------------------------------------
Kannada, despite having 60+ million speakers, is considered low-resource in NLP
because:
1. Limited digital text corpora compared to Hindi/English
2. Fewer annotated datasets for downstream tasks
3. Less representation in multilingual models during pretraining
4. Limited computational linguistic resources (POS taggers, parsers, etc.)

The IndicNLP dataset helps address this by providing curated Kannada news articles,
but the scale is still orders of magnitude smaller than English datasets like
AG News or Hindi resources.
"""

import logging
from typing import Dict, List, Optional, Tuple

from datasets import Dataset, DatasetDict, load_dataset
import numpy as np
from sklearn.model_selection import train_test_split
import pandas as pd

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import get_config

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_indicnlp_dataset() -> Optional[DatasetDict]:
    """
    Load the IndicNLP News Articles dataset for Kannada from HuggingFace.
    
    The dataset contains Kannada news articles categorized into:
    - Entertainment (ಮನೋರಂಜನೆ)
    - Sports (ಕ್ರೀಡೆ)
    - Technology (ತಂತ್ರಜ್ಞಾನ)
    
    Returns:
        DatasetDict containing the loaded dataset, or None if unavailable.
    
    Raises:
        Exception: If dataset loading fails and fallback is needed.
    """
    config = get_config()
    
    try:
        logger.info(f"Attempting to load dataset: {config.data.dataset_name}")
        logger.info(f"Loading subset: {config.data.dataset_subset} (Kannada)")
        
        # Load the Kannada subset of IndicNLP News Articles
        dataset = load_dataset(
            config.data.dataset_name,
            config.data.dataset_subset,
            trust_remote_code=True
        )
        
        logger.info(f"Successfully loaded dataset with splits: {list(dataset.keys())}")
        
        # Log dataset info
        for split_name, split_data in dataset.items():
            logger.info(f"  {split_name}: {len(split_data)} samples")
        
        return dataset
        
    except Exception as e:
        logger.warning(f"Failed to load IndicNLP dataset: {e}")
        logger.info("Will attempt to use fallback dataset or create synthetic data")
        return None


def create_synthetic_dataset() -> DatasetDict:
    """
    Create a synthetic Kannada news dataset for demonstration purposes.
    
    This is used when the IndicNLP dataset is unavailable. The synthetic data
    mimics real Kannada news articles across the three categories.
    
    Returns:
        DatasetDict with train/validation/test splits of synthetic data.
    """
    logger.warning("Creating synthetic Kannada dataset for demonstration")
    logger.warning("For actual research, please access the IndicNLP dataset from HuggingFace")
    
    # Sample Kannada text snippets for each category
    # These are placeholder examples - real data should be used for actual training
    
    entertainment_texts = [
        "ಚಲನಚಿತ್ರ ನಟ ಪ್ರಸಿದ್ಧ ನಟರು ಹೊಸ ಚಿತ್ರದಲ್ಲಿ ನಟಿಸುತ್ತಿದ್ದಾರೆ",
        "ಸಂಗೀತ ಕಾರ್ಯಕ್ರಮ ಬೆಂಗಳೂರಿನಲ್ಲಿ ನಡೆಯುತ್ತದೆ",
        "ನಟಿ ಹೊಸ ಚಿತ್ರದ ಪ್ರಚಾರ ಕಾರ್ಯಕ್ರಮ",
        "ಚಲನಚಿತ್ರೋತ್ಸವ ಮೈಸೂರಿನಲ್ಲಿ ಪ್ರಾರಂಭ",
        "ರಂಗಭೂಮಿ ಕಲಾವಿದರು ಪ್ರಶಸ್ತಿ ಪಡೆದರು",
    ] * 20  # Repeat to create more samples
    
    sports_texts = [
        "ಕ್ರಿಕೆಟ್ ಪಂದ್ಯ ಭಾರತ ತಂಡ ಗೆಲುವು",
        "ಫುಟ್ಬಾಲ್ ವಿಶ್ವಕಪ್ ಅರ್ಹತಾ ಪಂದ್ಯ",
        "ಕಬಡ್ಡಿ ತಂಡ ಚಾಂಪಿಯನ್ಶಿಪ್ ಗೆದ್ದಿದೆ",
        "ಟೆನಿಸ್ ಆಟಗಾರ ಅಂತರರಾಷ್ಟ್ರೀಯ ಪಂದ್ಯ ಗೆಲುವು",
        "ಒಲಂಪಿಕ್ಸ್ ಕ್ರೀಡಾಪಟು ಪದಕ ಗೆದ್ದರು",
    ] * 20
    
    technology_texts = [
        "ತಂತ್ರಜ್ಞಾನ ಕಂಪನಿ ಹೊಸ ಉತ್ಪನ್ನ ಬಿಡುಗಡೆ",
        "ಕೃತಕ ಬುದ್ಧಿಮತ್ತೆ ಹೊಸ ಅಭಿವೃದ್ಧಿ",
        "ಸ್ಮಾರ್ಟ್ ಫೋನ್ ಹೊಸ ಮಾದರಿ ಬಿಡುಗಡೆ",
        "ಸಾಫ್ಟ್ವೇರ್ ಕಂಪನಿ ಉದ್ಯೋಗ ಅವಕಾಶ",
        "ಇಂಟರ್ನೆಟ್ ಸೇವೆ ವಿಸ್ತರಣೆ ಗ್ರಾಮೀಣ ಪ್ರದೇಶ",
    ] * 20
    
    # Create combined dataset
    texts = entertainment_texts + sports_texts + technology_texts
    labels = [0] * len(entertainment_texts) + [1] * len(sports_texts) + [2] * len(technology_texts)
    
    # Create DataFrame
    df = pd.DataFrame({
        'text': texts,
        'label': labels
    })
    
    # Shuffle
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    logger.info(f"Created synthetic dataset with {len(df)} total samples")
    logger.info("Note: Synthetic data is for demonstration only")
    
    # Convert to HuggingFace Dataset
    dataset = Dataset.from_pandas(df)
    
    return dataset


def split_dataset(
    dataset: Dataset,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    stratify: bool = True,
    random_seed: int = 42
) -> DatasetDict:
    """
    Split a dataset into train/validation/test sets with stratification.
    
    Stratified splitting ensures that class distributions are preserved
    across all splits, which is crucial for imbalanced datasets.
    
    Args:
        dataset: HuggingFace Dataset to split.
        train_ratio: Proportion of data for training (default: 0.8).
        val_ratio: Proportion of data for validation (default: 0.1).
        test_ratio: Proportion of data for testing (default: 0.1).
        stratify: Whether to use stratified splitting (default: True).
        random_seed: Random seed for reproducibility (default: 42).
    
    Returns:
        DatasetDict with 'train', 'validation', and 'test' splits.
    
    Raises:
        ValueError: If ratios don't sum to 1.0.
    """
    # Validate ratios
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError(
            f"Ratios must sum to 1.0, got {train_ratio + val_ratio + test_ratio}"
        )
    
    logger.info(f"Splitting dataset: train={train_ratio}, val={val_ratio}, test={test_ratio}")
    
    # Convert to pandas for easier splitting
    df = dataset.to_pandas()
    
    # Get labels for stratification
    labels = df['label'].values if stratify else None
    
    # First split: train vs (val + test)
    train_df, temp_df = train_test_split(
        df,
        test_size=(val_ratio + test_ratio),
        stratify=labels,
        random_state=random_seed
    )
    
    # Second split: val vs test
    val_ratio_adjusted = val_ratio / (val_ratio + test_ratio)
    
    if stratify:
        temp_labels = temp_df['label'].values
    else:
        temp_labels = None
    
    val_df, test_df = train_test_split(
        temp_df,
        test_size=(1 - val_ratio_adjusted),
        stratify=temp_labels,
        random_state=random_seed
    )
    
    logger.info(f"Split sizes - Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    
    # Convert back to HuggingFace Datasets
    train_dataset = Dataset.from_pandas(train_df.reset_index(drop=True))
    val_dataset = Dataset.from_pandas(val_df.reset_index(drop=True))
    test_dataset = Dataset.from_pandas(test_df.reset_index(drop=True))
    
    return DatasetDict({
        'train': train_dataset,
        'validation': val_dataset,
        'test': test_dataset
    })


def get_class_distribution(dataset: Dataset) -> Dict[int, int]:
    """
    Calculate the class distribution in a dataset.
    
    Args:
        dataset: HuggingFace Dataset with 'label' column.
    
    Returns:
        Dictionary mapping label indices to counts.
    """
    df = dataset.to_pandas()
    distribution = df['label'].value_counts().sort_index().to_dict()
    return distribution


def load_and_prepare_data() -> DatasetDict:
    """
    Main function to load and prepare the Kannada news dataset.
    
    This function:
    1. Attempts to load the IndicNLP dataset from HuggingFace
    2. Falls back to synthetic data if unavailable
    3. Splits the data into train/validation/test sets
    4. Logs class distributions for verification
    
    Returns:
        DatasetDict with 'train', 'validation', and 'test' splits.
    """
    config = get_config()
    
    # Try loading IndicNLP dataset
    dataset_dict = load_indicnlp_dataset()
    
    if dataset_dict is not None:
        # If dataset has pre-defined splits, combine them first
        if 'train' in dataset_dict and 'validation' in dataset_dict and 'test' in dataset_dict:
            logger.info("Dataset already has train/val/test splits")
            return dataset_dict
        
        # If only train split exists, or splits need reorganization
        if 'train' in dataset_dict:
            logger.info("Re-splitting dataset to ensure proper stratification")
            full_dataset = dataset_dict['train']
        else:
            # Combine all available splits
            all_data = []
            for split in dataset_dict.keys():
                all_data.append(dataset_dict[split].to_pandas())
            combined_df = pd.concat(all_data, ignore_index=True)
            full_dataset = Dataset.from_pandas(combined_df)
        
        # Apply stratified splitting
        return split_dataset(
            full_dataset,
            train_ratio=config.data.train_ratio,
            val_ratio=config.data.val_ratio,
            test_ratio=config.data.test_ratio,
            stratify=config.data.stratify,
            random_seed=config.data.random_seed
        )
    
    # Fallback: Create synthetic dataset
    logger.warning("Using synthetic dataset - results will not be meaningful")
    logger.warning("For actual research, ensure IndicNLP dataset is accessible")
    
    synthetic_dataset = create_synthetic_dataset()
    
    return split_dataset(
        synthetic_dataset,
        train_ratio=config.data.train_ratio,
        val_ratio=config.data.val_ratio,
        test_ratio=config.data.test_ratio,
        stratify=config.data.stratify,
        random_seed=config.data.random_seed
    )


def main():
    """
    Test function to verify data loading works correctly.
    """
    logger.info("Testing data loading pipeline...")
    
    # Load and prepare data
    dataset = load_and_prepare_data()
    
    # Print summary
    print("\n" + "="*60)
    print("Dataset Summary")
    print("="*60)
    
    for split_name, split_data in dataset.items():
        print(f"\n{split_name.upper()} Split:")
        print(f"  Total samples: {len(split_data)}")
        
        dist = get_class_distribution(split_data)
        config = get_config()
        
        print("  Class distribution:")
        for label, count in dist.items():
            kannada_label = config.data.class_labels[label]
            english_label = config.data.class_labels_english[label]
            print(f"    {label} ({kannada_label}/{english_label}): {count}")
    
    print("\n" + "="*60)
    print("Data loading test completed successfully!")
    print("="*60)


if __name__ == "__main__":
    main()
