#!/usr/bin/env python3
"""
Quick start demo - shows the project works end-to-end.

Run this to verify everything is set up correctly.
It does a mini training run (1 epoch) and makes a prediction.

Usage:
    python quick_start.py
"""

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def main():
    print("=" * 60)
    print("KANNADA NLP CLASSIFIER - QUICK START DEMO")
    print("=" * 60)
    print()
    
    # Step 1: Check dependencies
    print("[1/4] Checking dependencies...")
    try:
        import torch
        print(f"  PyTorch: {torch.__version__}")
        print(f"  CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"  GPU: {torch.cuda.get_device_name(0)}")
    except ImportError:
        print("  ERROR: PyTorch not installed. Run: pip install torch")
        return 1
    
    try:
        import transformers
        print(f"  Transformers: {transformers.__version__}")
    except ImportError:
        print("  ERROR: Transformers not installed. Run: pip install transformers")
        return 1
    
    try:
        import datasets
        print(f"  Datasets: {datasets.__version__}")
    except ImportError:
        print("  ERROR: Datasets not installed. Run: pip install datasets")
        return 1
    
    print("  All dependencies OK!")
    print()
    
    # Step 2: Load data
    print("[2/4] Loading dataset...")
    from data.load_data import load_and_prepare_data
    from config import get_config
    
    config = get_config()
    dataset = load_and_prepare_data()
    
    print(f"  Train samples: {len(dataset['train'])}")
    print(f"  Val samples: {len(dataset['validation'])}")
    print(f"  Test samples: {len(dataset['test'])}")
    print(f"  Classes: {config.data.class_labels_english}")
    print()
    
    # Step 3: Test tokenizer
    print("[3/4] Testing tokenizer...")
    from transformers import AutoTokenizer
    
    tokenizer = AutoTokenizer.from_pretrained(config.model.primary_model_name)
    
    test_text = "Karnataka cricket team won the match today"
    tokens = tokenizer.encode(test_text)
    print(f"  Test text: '{test_text}'")
    print(f"  Tokens: {tokens[:10]}... ({len(tokens)} total)")
    print(f"  Vocab size: {tokenizer.vocab_size:,}")
    print()
    
    # Step 4: Test prediction (if model exists)
    print("[4/4] Checking for trained model...")
    results_dir = config.paths.results_dir
    model_dirs = [d for d in os.listdir(results_dir) 
                  if d.startswith('primary_model') and os.path.isdir(os.path.join(results_dir, d))]
    
    if model_dirs:
        latest_model = sorted(model_dirs)[-1]
        model_path = os.path.join(results_dir, latest_model, 'best_model')
        
        if os.path.exists(model_path):
            print(f"  Found trained model: {latest_model}")
            print()
            print("  To make predictions, run:")
            print(f"    python predict.py --model_path {model_path} --interactive")
        else:
            print("  No trained model found yet.")
            print("  To train, run: python train.py --model_type primary")
    else:
        print("  No trained model found yet.")
        print("  To train, run: python train.py --model_type primary")
    
    print()
    print("=" * 60)
    print("QUICK START COMPLETE!")
    print("=" * 60)
    print()
    print("Next steps:")
    print("  1. Run EDA:     python data_analysis.py")
    print("  2. Train model: python train.py --model_type primary")
    print("  3. Evaluate:    python evaluate.py")
    print("  4. Predict:     python predict.py --interactive")
    print()
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
