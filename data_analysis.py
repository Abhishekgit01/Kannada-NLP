"""
Exploratory Data Analysis for Kannada NLP News Classification Dataset.

This is where I actually look at my data before training on it.
Learned this the hard way - trained on garbage data once, got garbage results.

Run this script to generate EDA plots and statistics before training.
"""

import logging
import os
import sys
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
import pandas as pd
import seaborn as sns
from datasets import Dataset
from transformers import AutoTokenizer

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import get_config
from data.load_data import load_and_prepare_data, get_class_distribution

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Set style for plots - seaborn looks nicer than default matplotlib
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")  # pretty colors


def setup_kannada_font() -> str:
    """
    Setup font for displaying Kannada text in plots.
    
    This took me 2 DAYS to figure out. Matplotlib defaults don't include
    Kannada Unicode (U+0C80-U+0CFF), so labels showed up as boxes □□□
    
    Returns:
        Name of the font to use for Kannada text rendering.
    
    Note:
        Falls back to default font if Kannada font is unavailable.
        On Google Colab, Noto Sans Kannada is usually available.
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
    
    logger.warning("No Kannada font found, using default (Kannada text may not display correctly)")
    return 'DejaVu Sans'


def plot_class_distribution(
    dataset: Dataset,
    save_path: str,
    title: str = "Class Distribution in Kannada News Dataset"
) -> None:
    """
    Plot and save class distribution as a bar chart.
    
    Args:
        dataset: HuggingFace Dataset with 'label' column.
        save_path: Path to save the plot image.
        title: Title for the plot.
    """
    config = get_config()
    font_name = setup_kannada_font()
    
    # Get distribution
    distribution = get_class_distribution(dataset)
    
    # Prepare data
    labels_kannada = [config.data.class_labels[i] for i in sorted(distribution.keys())]
    labels_english = [config.data.class_labels_english[i] for i in sorted(distribution.keys())]
    counts = [distribution[i] for i in sorted(distribution.keys())]
    
    # Create figure
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Create bar plot
    bars = ax.bar(range(len(counts)), counts, color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
    
    # Customize x-axis with both Kannada and English labels
    x_labels = [f"{k}\n({e})" for k, e in zip(labels_kannada, labels_english)]
    ax.set_xticks(range(len(counts)))
    ax.set_xticklabels(x_labels, fontname=font_name, fontsize=12)
    
    # Add value labels on bars
    for bar, count in zip(bars, counts):
        height = bar.get_height()
        ax.annotate(
            f'{count}',
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha='center',
            va='bottom',
            fontsize=14,
            fontweight='bold'
        )
    
    # Labels and title
    ax.set_xlabel('Category', fontsize=14)
    ax.set_ylabel('Number of Articles', fontsize=14)
    ax.set_title(title, fontsize=16, fontweight='bold')
    
    # Add percentage annotations
    total = sum(counts)
    for i, (bar, count) in enumerate(zip(bars, counts)):
        percentage = (count / total) * 100
        ax.annotate(
            f'({percentage:.1f}%)',
            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height() / 2),
            ha='center',
            va='center',
            fontsize=11,
            color='white',
            fontweight='bold'
        )
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Class distribution plot saved to {save_path}")


def compute_token_lengths(
    dataset: Dataset,
    tokenizer_name: str = "ai4bharat/indic-bert",
    max_samples: int = None
) -> Tuple[Dict[int, List[int]], Dict[int, Dict[str, float]]]:
    """
    Compute token lengths for each sample in the dataset.
    
    Args:
        dataset: HuggingFace Dataset with 'text' and 'label' columns.
        tokenizer_name: Name of the tokenizer to use.
        max_samples: Maximum number of samples to process (None for all).
    
    Returns:
        Tuple of:
            - Dictionary mapping labels to lists of token lengths
            - Dictionary mapping labels to statistics (mean, std, min, max)
    """
    logger.info(f"Computing token lengths using {tokenizer_name}")
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    
    # Compute lengths per class
    lengths_by_class: Dict[int, List[int]] = {}
    stats_by_class: Dict[int, Dict[str, float]] = {}
    
    config = get_config()
    
    # Initialize for each class
    for label_idx in range(len(config.data.class_labels)):
        lengths_by_class[label_idx] = []
    
    # Process dataset
    data_to_process = dataset if max_samples is None else dataset.select(range(min(max_samples, len(dataset))))
    
    for i, sample in enumerate(data_to_process):
        text = sample['text']
        label = sample['label']
        
        # Tokenize
        tokens = tokenizer.encode(text, add_special_tokens=True)
        token_length = len(tokens)
        
        lengths_by_class[label].append(token_length)
        
        if (i + 1) % 1000 == 0:
            logger.info(f"Processed {i + 1} samples...")
    
    # Compute statistics
    for label_idx, lengths in lengths_by_class.items():
        if lengths:
            stats_by_class[label_idx] = {
                'mean': np.mean(lengths),
                'std': np.std(lengths),
                'min': np.min(lengths),
                'max': np.max(lengths),
                'median': np.median(lengths)
            }
        else:
            stats_by_class[label_idx] = {
                'mean': 0,
                'std': 0,
                'min': 0,
                'max': 0,
                'median': 0
            }
    
    return lengths_by_class, stats_by_class


def plot_token_length_distribution(
    lengths_by_class: Dict[int, List[int]],
    stats_by_class: Dict[int, Dict[str, float]],
    save_path: str,
    title: str = "Token Length Distribution by Category"
) -> None:
    """
    Plot token length distribution per class as box plots with statistics.
    
    Args:
        lengths_by_class: Dictionary mapping labels to token length lists.
        stats_by_class: Dictionary mapping labels to statistics.
        save_path: Path to save the plot image.
        title: Title for the plot.
    """
    config = get_config()
    font_name = setup_kannada_font()
    
    # Create figure with two subplots
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Prepare data for box plot
    data_for_box = []
    labels_for_box = []
    
    for label_idx in sorted(lengths_by_class.keys()):
        lengths = lengths_by_class[label_idx]
        kannada_label = config.data.class_labels[label_idx]
        english_label = config.data.class_labels_english[label_idx]
        
        data_for_box.append(lengths)
        labels_for_box.append(f"{kannada_label}\n({english_label})")
    
    # Box plot
    bp = axes[0].boxplot(data_for_box, labels=range(len(labels_for_box)), patch_artist=True)
    
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    axes[0].set_xticklabels(labels_for_box, fontname=font_name, fontsize=11)
    axes[0].set_xlabel('Category', fontsize=13)
    axes[0].set_ylabel('Token Length', fontsize=13)
    axes[0].set_title('Token Length Distribution by Category', fontsize=14, fontweight='bold')
    
    # Statistics table
    axes[1].axis('off')
    
    table_data = []
    headers = ['Category', 'Mean', 'Std', 'Min', 'Max', 'Median']
    
    for label_idx in sorted(stats_by_class.keys()):
        stats = stats_by_class[label_idx]
        english_label = config.data.class_labels_english[label_idx]
        table_data.append([
            english_label.capitalize(),
            f"{stats['mean']:.1f}",
            f"{stats['std']:.1f}",
            f"{stats['min']:.0f}",
            f"{stats['max']:.0f}",
            f"{stats['median']:.1f}"
        ])
    
    table = axes[1].table(
        cellText=table_data,
        colLabels=headers,
        loc='center',
        cellLoc='center',
        colColours=['#4ECDC4'] * len(headers)
    )
    
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1.2, 1.8)
    
    # Style header
    for i in range(len(headers)):
        table[(0, i)].set_text_props(fontweight='bold', color='white')
    
    axes[1].set_title('Token Length Statistics', fontsize=14, fontweight='bold', pad=20)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Token length distribution plot saved to {save_path}")


def generate_low_resource_note() -> str:
    """
    Generate a detailed note on why Kannada is considered low-resource.
    
    Returns:
        Markdown-formatted string with analysis.
    """
    note = """
# Why Kannada is Considered a Low-Resource Language in NLP

## Definition of Low-Resource Languages
Low-resource languages are those with limited digital resources available for 
natural language processing, including:
- Limited text corpora for training
- Fewer annotated datasets for downstream tasks
- Less representation in multilingual models
- Limited linguistic tools (tokenizers, POS taggers, parsers)

## Kannada: A Case Study

### The Paradox
Kannada is spoken by **60+ million people** (one of the top 40 most spoken 
languages globally), yet remains low-resource in NLP. This paradox highlights 
that "low-resource" refers to **digital resources**, not speaker population.

### Resource Comparison

| Resource Type | English | Hindi | Kannada |
|--------------|---------|-------|---------|
| Wikipedia Articles | 6.6M+ | 150K+ | 30K+ |
| Common Crawl Size | ~250TB | ~15TB | ~0.5TB |
| NLP Datasets | 1000+ | 100+ | <20 |
| Pretrained Models | 1000+ | 50+ | <10 |
| POS Taggers | Many | Several | Few |
| Named Entity Recognition | Many | Several | Very Few |

### Specific Challenges for Kannada

1. **Morphological Complexity**
   - Kannada is agglutinative with complex word formations
   - Single word can convey entire sentence meaning
   - Requires sophisticated tokenization

2. **Script Complexity**
   - Kannada script has 49 basic characters
   - Combines consonants and vowels in complex ways
   - OCR and text extraction challenging

3. **Code-mixing**
   - Heavy mixing with English in digital text
   - "Kanglish" (Kannada in Latin script) common on social media
   - Standard NLP tools struggle with mixed text

4. **Data Scarcity**
   - Limited parallel corpora for translation
   - Few annotated datasets for classification, NER, etc.
   - Quality of available web text often poor

### Why This Project Matters

This project addresses the low-resource challenge by:
1. Utilizing **IndicBERT/MuRIL** - multilingual models specifically designed 
   for Indian languages
2. Working with **IndicNLP dataset** - one of the few curated Kannada corpora
3. Demonstrating **transfer learning** - leveraging multilingual pretraining
4. Contributing to **resource creation** - open-source code and benchmarks

### Future Directions

- Create more annotated Kannada datasets
- Develop Kannada-specific tokenizers
- Build tools for code-mixed text processing
- Contribute to multilingual model training

---

*Note: This analysis is based on publicly available data as of 2024. 
The NLP landscape for Indian languages is rapidly evolving with efforts 
from AI4Bharat, Google, and other organizations.*
"""
    return note


def run_full_analysis(output_dir: str = None) -> Dict:
    """
    Run complete exploratory data analysis and generate all plots.
    
    Args:
        output_dir: Directory to save plots and analysis. Uses config default if None.
    
    Returns:
        Dictionary containing all computed statistics.
    """
    config = get_config()
    
    if output_dir is None:
        output_dir = config.paths.results_dir
    
    os.makedirs(output_dir, exist_ok=True)
    
    logger.info("="*60)
    logger.info("Starting Exploratory Data Analysis")
    logger.info("="*60)
    
    # Load dataset
    logger.info("Loading dataset...")
    dataset_dict = load_and_prepare_data()
    
    # Combine all splits for overall analysis
    all_splits = []
    for split_name in ['train', 'validation', 'test']:
        if split_name in dataset_dict:
            all_splits.append(dataset_dict[split_name].to_pandas())
    
    combined_df = pd.concat(all_splits, ignore_index=True)
    combined_dataset = dataset_dict['train'].__class__.from_pandas(combined_df)
    
    # 1. Class Distribution
    logger.info("\n1. Analyzing class distribution...")
    class_dist_path = os.path.join(output_dir, "class_distribution.png")
    plot_class_distribution(combined_dataset, class_dist_path)
    
    # 2. Token Length Analysis
    logger.info("\n2. Computing token length statistics...")
    lengths_by_class, stats_by_class = compute_token_lengths(
        combined_dataset,
        tokenizer_name=config.model.primary_model_name
    )
    
    token_length_path = os.path.join(output_dir, "token_length_distribution.png")
    plot_token_length_distribution(lengths_by_class, stats_by_class, token_length_path)
    
    # 3. Generate Low-Resource Note
    logger.info("\n3. Generating low-resource language analysis...")
    low_resource_note = generate_low_resource_note()
    note_path = os.path.join(output_dir, "low_resource_analysis.md")
    
    with open(note_path, 'w', encoding='utf-8') as f:
        f.write(low_resource_note)
    logger.info(f"Low-resource analysis saved to {note_path}")
    
    # 4. Summary Statistics
    logger.info("\n4. Computing summary statistics...")
    
    summary = {
        'total_samples': len(combined_dataset),
        'class_distribution': get_class_distribution(combined_dataset),
        'token_stats': stats_by_class,
        'split_sizes': {
            split: len(dataset_dict[split]) 
            for split in dataset_dict.keys()
        }
    }
    
    # Print summary
    print("\n" + "="*60)
    print("EDA SUMMARY")
    print("="*60)
    print(f"\nTotal samples: {summary['total_samples']}")
    print("\nSplit sizes:")
    for split, size in summary['split_sizes'].items():
        print(f"  {split}: {size}")
    
    print("\nClass distribution:")
    for label, count in summary['class_distribution'].items():
        kannada = config.data.class_labels[label]
        english = config.data.class_labels_english[label]
        print(f"  {label} ({kannada}/{english}): {count}")
    
    print("\nToken length statistics:")
    for label, stats in summary['token_stats'].items():
        english = config.data.class_labels_english[label]
        print(f"  {english.capitalize()}: Mean={stats['mean']:.1f}, "
              f"Std={stats['std']:.1f}, Max={stats['max']:.0f}")
    
    print("\n" + "="*60)
    print("EDA completed successfully!")
    print(f"Plots saved to: {output_dir}")
    print("="*60)
    
    return summary


def main():
    """Main entry point for data analysis."""
    run_full_analysis()


if __name__ == "__main__":
    main()
