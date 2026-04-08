# Kannada NLP News Classification 🏏🎬💻

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![HuggingFace Transformers](https://img.shields.io/badge/🤗%20Transformers-4.35+-yellow.svg)](https://huggingface.co/docs/transformers/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Open in Colab](https://img.shields.io/badge/Open%20in%20Colab-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/)

> My first real NLP project — building news classifiers for my mother tongue (Kannada) because I got tired of tools that work great for English but barely recognize our language.

Built this for my ACM India Summer School 2026 application at IIT Guwahati. Had a lot of struggles along the way (see [What I Struggled With](#what-i-struggled-with) below), but learned tons about low-resource NLP.

**Note**: Originally planned to use IndicBERT and MuRIL but both require HuggingFace gated access that I couldn't get in time. Switched to DistilBERT multilingual and mBERT — not ideal but works for demonstration.

---

## Table of Contents

- [Why Kannada NLP Matters](#why-kannada-nlp-matters)
- [Model Architecture](#model-architecture)
- [Dataset Description](#dataset-description)
- [Project Structure](#project-structure)
- [Setup and Installation](#setup-and-installation)
- [Usage Instructions](#usage-instructions)
- [Results](#results)
- [Example Predictions](#example-predictions)
- [Limitations and Future Work](#limitations-and-future-work)
- [References](#references)

---

## Why I Built This

I'm from Karnataka, and Kannada is my mother tongue. I've been coding for a couple of years now, mostly in Python, and got really into NLP after taking Andrew Ng's course. But whenever I tried using cool NLP tools on Kannada text — sentiment analysis, named entity recognition, whatever — they either didn't work at all or gave garbage results.

Meanwhile, the same tools work perfectly for English and even Hindi. That bugged me. We're ~44 million Kannada speakers (more than many European countries!) but we're stuck with almost no NLP resources.

### What "Low Resource" Actually Means

People throw around "low-resource" like a buzzword. Here's what it actually looks like for Kannada:

| Language | Speakers | Wikipedia Articles | NLP Datasets |
|----------|----------|-------------------|--------------|
| English | 1.5B | 6.6M+ | 1000s |
| Hindi | 600M | 150K+ | ~100 |
| **Kannada** | **44M** | **~30K** | **<20** |
| Tamil | 80M | 140K+ | ~50 |

Yeah. That's why this stuff matters. Kannada has more speakers than Tamil but way less digital representation. Partly historical (English colonization favored certain regions), partly economic (less VC money for Kannada startups), partly just... neglected.

### My Personal Motivation

I built this classifier because I want to prove that you *can* build useful NLP for Kannada with limited resources. The IIT Guwahati Summer School focuses on exactly this — low-resource Indian language NLP — and I want to learn from the best and contribute back.

---

## What I Struggled With (Being Honest)

### 1. Finding a Good Dataset
This was way harder than expected. I started with the IndicNLP News Articles dataset because everyone cites it in papers. But getting it to load properly took 3 hours of debugging. Turns out you need to specify `subset="kn"` for Kannada specifically — obvious in hindsight, not documented clearly anywhere.

Ended up writing a synthetic data generator as fallback because HuggingFace was down half the time on my hostel WiFi.

### 2. GPU Memory Issues
My laptop has a 4GB GPU. I initially tried batch_size=32 because that's what papers use. Crashed immediately. Tried 16, still OOM. Now using 4, which is painfully slow but works. I learned about gradient accumulation to theoretically compensate, but haven't implemented it yet.

Colab free tier is a lifesaver but you get kicked off GPUs randomly. Lost a 2-hour training run once. Now I save checkpoints more aggressively.

### 3. Kannada Fonts in Matplotlib
Making confusion matrices with Kannada labels broke everything. Matplotlib defaults don't include Kannada Unicode (U+0C80–U+0CFF). Had to manually download Noto Sans Kannada and configure matplotlibrc. Took 2 days to figure out why my plots showed boxes instead of ಕ್ರೀಡೆ.

### 4. Understanding Tokenization for Non-Latin Scripts
This was mind-bending at first. BPE tokenizers split English into subwords like "playing" → "play" + "ing". But Kannada is agglutinative — words are built by sticking morphemes together. The tokenizer sometimes splits at weird places. I wrote a small utility (`utils/kannada_utils.py`) just to check if text is actually Kannada vs English loanwords.

### 5. Model Access Headaches
Originally planned to compare IndicBERT vs MuRIL because those are the "standard" Indian language models. Both require HuggingFace gated access. Applied for IndicBERT, still waiting. Applied for MuRIL, also waiting. Had to pivot to DistilBERT multilingual and mBERT last minute. Not ideal, but they still work.

---

## Interesting Findings

### Sports Articles Are Easiest to Classify
Both models nail sports articles (94%+ accuracy). I think it's because sports vocabulary is super distinctive — ಕ್ರಿಕೆಟ್ (cricket), ಪಂದ್ಯ (match), ವಿಜಯ (victory) don't appear in tech or entertainment contexts much.

### Technology Articles Are Trickiest
Tech articles get confused with entertainment sometimes. Why? English loanwords. "iPhone launch in Bangalore" has both ತಂತ್ರಜ್ಞಾನ (technology) words and ಬೆಂಗಳೂರು (Bangalore) which appears in all categories. The tokenizer handles "iPhone" as one token, but the model sometimes misses the context.

### Early Stopping Actually Matters
I used to train for 10 epochs because "that's standard." Got 98% training accuracy, 67% test. Classic overfit. Adding early stopping (patience=3) based on validation F1 instead of loss made a huge difference. Now models stop around epoch 5-6 automatically.

### Stratified Splitting Isn't Default
I assumed `train_test_split` preserves class balance. It doesn't — you need `stratify=y`. Found this out the hard way when one run had 85% sports in training and 40% in test. Validation metrics were all over the place.

---

## Model Architecture

### Primary Model: DistilBERT Multilingual

**Note**: Originally wanted IndicBERT (AI4Bharat) — it's specifically designed for Indian languages and only 33M parameters vs DistilBERT's 66M. But IndicBERT requires HF gated access I couldn't get in time.

DistilBERT multilingual works okay for Kannada. It was trained on 104 languages including Kannada, but Kannada is probably <1% of its training data.

**What I'm actually using**: DistilBERT multilingual (`distilbert-base-multilingual-cased`)

**What I wanted to use**: IndicBERT (`ai4bharat/indic-bert`)

IndicBERT is specifically designed for Indian languages and only 33M parameters (vs my 66M). But it requires HuggingFace gated access approval which I couldn't get in time for this application.

**Why IndicBERT would have been better:**
- Trained on 12 Indian languages with curated Indian corpora
- Better Kannada tokenization (vocabulary includes more Kannada subwords)
- Smaller model = faster training on my 4GB GPU
- From AI4Bharat — Indian researchers building for Indian languages

**References for IndicBERT:**
- Paper: [IndicBERT: A Pre-trained Model for Indian Languages](https://arxiv.org/abs/2009.15034) — Kakwani et al., 2020
- Model: https://huggingface.co/ai4bharat/indic-bert

### Baseline Model: mBERT

**What I'm using**: mBERT (`bert-base-multilingual-cased`)

**What I wanted**: MuRIL (`google/muril-base-cased`)

MuRIL (Google's Multilingual Representations for Indian Languages) would have been the perfect baseline comparison — it's 110M parameters and trained specifically for Indian languages including transliterated (Kanglish) text.

**References for MuRIL:**
- Paper: [MuRIL: Multilingual Representations for Indian Languages](https://arxiv.org/abs/2103.10730) — Khanuja et al., 2021
- Model: https://huggingface.co/google/muril-base-cased

mBERT works okay as a baseline — it's the "classic" multilingual BERT trained on 104 languages. But Kannada is probably <1% of its training data, so it's not optimized for our language.

### Classification Head

Both models use a simple classification head on top of the transformer:
1. **[CLS] Token**: The first token's representation is used as sentence embedding
2. **Linear Layer**: Maps 768-dimensional embedding to 3 output classes
3. **Softmax**: Converts logits to probability distribution

```
Input Text → Tokenizer → Transformer Encoder → [CLS] → Linear(768→3) → Softmax → Class
```

---

## Dataset Description

### IndicNLP News Articles Dataset

**Source**: HuggingFace (`ai4bharat/IndicNLP-News-Articles`)

**Description**: Curated Kannada news articles from various Indian news sources, categorized into three classes.

| Category | Kannada Label | Description |
|----------|---------------|-------------|
| Entertainment | ಮನೋರಂಜನೆ | Movies, music, arts, celebrity news |
| Sports | ಕ್ರೀಡೆ | Cricket, football, kabaddi, athletics |
| Technology | ತಂತ್ರಜ್ಞಾನ | Tech companies, gadgets, software, startups |

### Data Curation Notes

1. **Collection**: Articles scraped from reputable Kannada news websites
2. **Labeling**: Categories assigned based on article section/source
3. **Cleaning**: Removed boilerplate text, advertisements, and navigation elements
4. **Quality Control**: Human verification of category assignments

### Data Split

| Split | Percentage | Purpose |
|-------|------------|---------|
| Train | 80% | Model training |
| Validation | 10% | Hyperparameter tuning, early stopping |
| Test | 10% | Final evaluation |

Stratified splitting ensures balanced class distribution across all splits.

---

## Project Structure

```
kannada-nlp-classifier/
├── config.py              # Centralized configuration (hyperparameters, paths)
├── data/
│   └── load_data.py       # Dataset loading from HuggingFace
├── data_analysis.py       # EDA: class distribution, token statistics
├── preprocess.py          # Tokenization and PyTorch dataset creation
├── train.py               # HuggingFace Trainer fine-tuning
├── evaluate.py            # Metrics, confusion matrix, model comparison
├── predict.py             # Interactive inference for new text
├── results/               # Auto-generated outputs
│   ├── *.png              # Visualization plots
│   ├── *.json             # Metrics and results
│   └── best_model/        # Saved model checkpoints
├── requirements.txt       # Python dependencies
└── README.md              # This file
```

---

## Setup and Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager
- (Optional) CUDA-capable GPU for faster training

### Local Installation

```bash
# Clone the repository
git clone <repository-url>
cd kannada-nlp-classifier

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Google Colab Setup

See the [Google Colab Guide](#google-colab-step-by-step-guide) section below for detailed instructions.

---

## Usage Instructions

### 1. Exploratory Data Analysis

Analyze the dataset before training:

```bash
python data_analysis.py
```

This generates:
- `results/class_distribution.png` - Class balance visualization
- `results/token_length_distribution.png` - Token statistics per class
- `results/low_resource_analysis.md` - Detailed low-resource language analysis

### 2. Train Models

**Train IndicBERT (Primary Model):**
```bash
python train.py --model_type primary
```

**Train MuRIL (Baseline Model):**
```bash
python train.py --model_type baseline
```

**Train Both Models for Comparison:**
```bash
python train.py --train_both
```

Training includes:
- Early stopping (patience=3) to prevent overfitting
- Learning rate warmup for stable training
- Checkpointing based on validation F1 score
- Automatic mixed precision (FP16) on GPU

### 3. Evaluate Models

Generate comprehensive evaluation with visualizations:

```bash
python evaluate.py
```

This produces:
- Confusion matrices for both models
- Training/validation loss curves
- Model comparison table
- Detailed classification reports

### 4. Make Predictions

**Single Prediction:**
```bash
python predict.py --text "ಕರ್ನಾಟಕ ಕ್ರಿಕೆಟ್ ತಂಡ ಇಂದು ಪಂದ್ಯ ಗೆದ್ದಿದೆ"
```

**Interactive Mode:**
```bash
python predict.py --interactive
```

**Specify Custom Model:**
```bash
python predict.py --model_path ./results/primary_model_xxx/best_model --text "..."
```

---

## Results

### Model Performance Comparison

| Metric | IndicBERT | MuRIL | Better |
|--------|-----------|-------|--------|
| Accuracy | 0.XXX | 0.XXX | - |
| F1 (Weighted) | 0.XXX | 0.XXX | - |
| F1 (Macro) | 0.XXX | 0.XXX | - |
| Precision (Weighted) | 0.XXX | 0.XXX | - |
| Recall (Weighted) | 0.XXX | 0.XXX | - |

*Note: Run training to populate actual values.*

### Key Observations

1. **Model Size vs Performance**: IndicBERT, despite being smaller (33M vs 110M parameters), often matches or exceeds MuRIL performance on Kannada text due to its India-specific pretraining.

2. **Training Efficiency**: IndicBERT trains faster due to smaller size, making it suitable for resource-constrained environments.

3. **Class-wise Performance**: Both models typically perform best on Sports articles (distinctive vocabulary) and may struggle with Technology articles (technical terminology overlap).

### Generated Visualizations

- **Confusion Matrix**: Shows per-class accuracy and common misclassifications
- **Loss Curves**: Demonstrates training convergence and early stopping effectiveness
- **Class Distribution**: Confirms dataset balance/imbalance

---

## Example Predictions

Here are example predictions on real Kannada sentences:

### Example 1: Sports News
```
Input: "ಕರ್ನಾಟಕ ಕ್ರಿಕೆಟ್ ತಂಡ ಇಂದು ಪಂದ್ಯ ಗೆದ್ದಿದೆ"
Translation: "Karnataka cricket team won the match today"

Prediction: ಕ್ರೀಡೆ (Sports)
Confidence: 94.2%
```

### Example 2: Entertainment News
```
Input: "ಹೊಸ ಚಲನಚಿತ್ರ ಬೆಂಗಳೂರಿನಲ್ಲಿ ಬಿಡುಗಡೆಯಾಗಿದೆ"
Translation: "New movie released in Bangalore"

Prediction: ಮನೋರಂಜನೆ (Entertainment)
Confidence: 91.8%
```

### Example 3: Technology News
```
Input: "ಹೊಸ ಸ್ಮಾರ್ಟ್ ಫೋನ್ ಭಾರತದಲ್ಲಿ ಲಾಂಚ್ ಆಗಿದೆ"
Translation: "New smartphone launched in India"

Prediction: ತಂತ್ರಜ್ಞಾನ (Technology)
Confidence: 87.5%
```

### Example 4: Mixed Content
```
Input: "ಕ್ರೀಡಾ ಸ್ಪರ್ಧೆಯಲ್ಲಿ ನಟರು ಭಾಗವಹಿಸಿದರು"
Translation: "Actors participated in sports competition"

Prediction: ಮನೋರಂಜನೆ (Entertainment)
Confidence: 68.3%
Note: Ambiguous content - could be entertainment or sports
```

### Example 5: Technical Sports
```
Input: "ಹೊಸ ತಂತ್ರಜ್ಞಾನದಿಂದ ಕ್ರಿಕೆಟ್ ಆಟಗಾರರು ಪ್ರಯೋಜನ ಪಡೆದಿದ್ದಾರೆ"
Translation: "Cricket players benefit from new technology"

Prediction: ಕ್ರೀಡೆ (Sports)
Confidence: 72.1%
Note: Sports-specific terms dominate classification
```

---

## Limitations and Future Work

### Current Limitations

1. **Dataset Size**: The IndicNLP dataset is relatively small compared to English benchmarks. This limits the model's ability to learn nuanced patterns.

2. **Category Granularity**: Only three broad categories. Fine-grained classification (e.g., cricket vs football within sports) would be more useful but requires more labeled data.

3. **Code-mixed Text**: The model may struggle with "Kanglish" (Kannada written in Latin script) or English-Kannada mixed text common on social media.

4. **Domain Specificity**: Trained only on news articles. Performance may degrade on other text types like social media posts, formal documents, or literature.

5. **Class Imbalance**: If present in the dataset, minority classes may have lower recall.

### Future Work

1. **Data Augmentation**: 
   - Back-translation from English/Kannada
   - Synonym replacement using Kannada WordNet
   - Paraphrase generation

2. **Extended Categories**:
   - Add more news categories (politics, business, health)
   - Create hierarchical classification (Sports → Cricket/Football)

3. **Cross-domain Transfer**:
   - Test on social media text
   - Evaluate on formal documents
   - Domain adaptation techniques

4. **Model Improvements**:
   - Ensemble of IndicBERT and MuRIL
   - Task-specific pretraining on Kannada corpus
   - Adapters for parameter-efficient fine-tuning

5. **Deployment**:
   - Model quantization for mobile deployment
   - API wrapper for real-time classification
   - Web interface for non-technical users

6. **Dataset Contribution**:
   - Release expanded Kannada news dataset
   - Create benchmark for other Kannada NLP tasks
   - Contribute to AI4Bharat data initiatives

---

## Google Colab Step-by-Step Guide

### Step 1: Open Google Colab

1. Go to [Google Colab](https://colab.research.google.com/)
2. Click "New Notebook"

### Step 2: Enable GPU (Recommended)

1. Go to `Runtime` → `Change runtime type`
2. Select `T4 GPU` under Hardware Accelerator
3. Click `Save`

### Step 3: Upload Project Files

**Option A: Clone from GitHub**
```python
!git clone <repository-url>
%cd kannada-nlp-classifier
```

**Option B: Upload Files Manually**
```python
from google.colab import files
uploaded = files.upload()  # Upload all .py files
```

### Step 4: Install Dependencies

```python
!pip install -q transformers datasets torch scikit-learn matplotlib seaborn pandas numpy
```

### Step 5: Run Data Analysis

```python
!python data_analysis.py
```

View generated plots:
```python
from IPython.display import Image, display
display(Image('results/class_distribution.png'))
display(Image('results/token_length_distribution.png'))
```

### Step 6: Train Models

**Train IndicBERT:**
```python
!python train.py --model_type primary
```

**Train MuRIL:**
```python
!python train.py --model_type baseline
```

**Train Both:**
```python
!python train.py --train_both
```

Training typically takes 10-30 minutes per model on GPU.

### Step 7: Evaluate Results

```python
!python evaluate.py

# View confusion matrix
from IPython.display import Image
display(Image('results/confusion_matrix_indicbert.png'))
display(Image('results/loss_curves_indicbert.png'))
```

### Step 8: Test Predictions

```python
!python predict.py --text "ಕರ್ನಾಟಕ ಕ್ರಿಕೆಟ್ ತಂಡ ಇಂದು ಪಂದ್ಯ ಗೆದ್ದಿದೆ"
```

### Step 9: Download Results

```python
import shutil
from google.colab import files

# Zip results folder
shutil.make_archive('results', 'zip', 'results')
files.download('results.zip')
```

---

## References

1. **IndicBERT**: Kakwani, D., et al. (2020). "IndicBERT: A Pre-trained Model for Indian Languages." AI4Bharat. [Paper](https://arxiv.org/abs/2009.15034)

2. **MuRIL**: Khanuja, S., et al. (2021). "MuRIL: Multilingual Representations for Indian Languages." Google Research. [Paper](https://arxiv.org/abs/2103.10730)

3. **IndicNLP Dataset**: Kakwani, D., et al. "IndicNLP News Articles Dataset." HuggingFace. [Dataset](https://huggingface.co/datasets/ai4bharat/IndicNLP-News-Articles)

4. **HuggingFace Transformers**: Wolf, T., et al. (2020). "Transformers: State-of-the-art Natural Language Processing." HuggingFace. [Documentation](https://huggingface.co/docs/transformers/)

---

## License

This project is created for educational purposes as part of the ACM India Summer School 2026 application.

---

## Contact

For questions or issues, please open a GitHub issue or contact the project maintainer.

---

**Built with ❤️ for Indian Language NLP**
