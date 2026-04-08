"""
Inference script for Kannada NLP News Classification.

This script takes raw Kannada text input and returns the predicted news category.
Can be used interactively from terminal or imported as a module.

Usage:
    python predict.py --text "ಕರ್ನಾಟಕ ಕ್ರಿಕೆಟ್ ತಂಡ ಇಂದು ಪಂದ್ಯ ಗೆದ್ದಿದೆ"
    python predict.py --interactive
    python predict.py --model_path ./results/primary_model_xxx/best_model
"""

import argparse
import logging
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import get_config

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class KannadaNewsClassifier:
    """
    Classifier for predicting Kannada news article categories.
    
    This class wraps a trained model and provides easy-to-use prediction
    methods for single texts or batches.
    
    Attributes:
        model: The trained sequence classification model.
        tokenizer: The tokenizer for the model.
        device: Device to run inference on (CPU or CUDA).
        class_labels: List of Kannada class labels.
        class_labels_english: List of English class labels.
    """
    
    def __init__(
        self,
        model_path: str,
        device: str = None
    ):
        """
        Initialize the classifier with a trained model.
        
        Args:
            model_path: Path to the saved model directory.
            device: Device to use ('cuda' or 'cpu'). Auto-detected if None.
        """
        self.config = get_config()
        
        # Set device
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        
        logger.info(f"Loading model from: {model_path}")
        logger.info(f"Using device: {self.device}")
        
        # Load model and tokenizer
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        
        # Move model to device
        self.model = self.model.to(self.device)
        self.model.eval()  # Set to evaluation mode
        
        # Set class labels
        self.class_labels = self.config.data.class_labels
        self.class_labels_english = self.config.data.class_labels_english
        
        logger.info("Model loaded successfully!")
    
    def predict(
        self,
        text: str,
        return_probabilities: bool = False
    ) -> Dict:
        """
        Predict the category for a single Kannada text.
        
        Args:
            text: Kannada text string to classify.
            return_probabilities: Whether to return class probabilities.
        
        Returns:
            Dictionary containing:
                - 'label_kannada': Predicted label in Kannada
                - 'label_english': Predicted label in English
                - 'label_index': Integer label index
                - 'confidence': Prediction confidence (probability)
                - 'probabilities': All class probabilities (if requested)
        """
        # Tokenize
        inputs = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.config.training.max_seq_length,
            return_tensors='pt'
        )
        
        # Move to device
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Predict
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            
            # Get probabilities
            probabilities = torch.softmax(logits, dim=-1)
            
            # Get predicted class
            predicted_class = torch.argmax(probabilities, dim=-1).item()
            confidence = probabilities[0][predicted_class].item()
        
        result = {
            'label_kannada': self.class_labels[predicted_class],
            'label_english': self.class_labels_english[predicted_class],
            'label_index': predicted_class,
            'confidence': confidence
        }
        
        if return_probabilities:
            result['probabilities'] = {
                self.class_labels_english[i]: probabilities[0][i].item()
                for i in range(len(self.class_labels))
            }
        
        return result
    
    def predict_batch(
        self,
        texts: List[str],
        return_probabilities: bool = False
    ) -> List[Dict]:
        """
        Predict categories for multiple texts.
        
        Args:
            texts: List of Kannada text strings.
            return_probabilities: Whether to return class probabilities.
        
        Returns:
            List of prediction dictionaries.
        """
        return [self.predict(text, return_probabilities) for text in texts]
    
    def print_prediction(self, text: str, show_probabilities: bool = True) -> None:
        """
        Print a formatted prediction for a text.
        
        Args:
            text: Kannada text to classify.
            show_probabilities: Whether to show all class probabilities.
        """
        result = self.predict(text, return_probabilities=show_probabilities)
        
        print("\n" + "="*60)
        print("PREDICTION RESULT")
        print("="*60)
        print(f"\nInput Text: {text}")
        print(f"\nPredicted Category:")
        print(f"  Kannada: {result['label_kannada']}")
        print(f"  English: {result['label_english']}")
        print(f"  Confidence: {result['confidence']:.2%}")
        
        if show_probabilities and 'probabilities' in result:
            print(f"\nClass Probabilities:")
            for label, prob in result['probabilities'].items():
                bar = '█' * int(prob * 20)
                print(f"  {label:15s}: {prob:.2%} {bar}")
        
        print("="*60)


def find_latest_model(model_type: str = "primary") -> Optional[str]:
    """
    Find the latest trained model of a given type.
    
    Args:
        model_type: "primary" for IndicBERT or "baseline" for MuRIL.
    
    Returns:
        Path to the latest model, or None if not found.
    """
    config = get_config()
    results_dir = config.paths.results_dir
    
    if not os.path.exists(results_dir):
        return None
    
    # Look for model directories
    model_dirs = []
    for item in os.listdir(results_dir):
        if model_type in item and os.path.isdir(os.path.join(results_dir, item)):
            model_path = os.path.join(results_dir, item, 'best_model')
            if os.path.exists(model_path):
                model_dirs.append(model_path)
    
    if not model_dirs:
        return None
    
    # Return the most recently modified
    model_dirs.sort(key=lambda x: os.path.getmtime(x), reverse=True)
    return model_dirs[0]


def run_interactive_mode(classifier: KannadaNewsClassifier) -> None:
    """
    Run the classifier in interactive mode.
    
    Allows user to enter Kannada text and get predictions repeatedly.
    
    Args:
        classifier: Initialized KannadaNewsClassifier instance.
    """
    print("\n" + "="*60)
    print("KANNADA NEWS CLASSIFIER - Interactive Mode")
    print("="*60)
    print("\nEnter Kannada text to classify (or 'quit' to exit):")
    print("Categories: Entertainment (ಮನೋರಂಜನೆ), Sports (ಕ್ರೀಡೆ), Technology (ತಂತ್ರಜ್ಞಾನ)")
    print("-"*60)
    
    while True:
        try:
            text = input("\n> ").strip()
            
            if text.lower() in ['quit', 'exit', 'q']:
                print("\nGoodbye!")
                break
            
            if not text:
                print("Please enter some text.")
                continue
            
            # Make prediction
            classifier.print_prediction(text, show_probabilities=True)
            
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            logger.error(f"Error processing input: {e}")
            print(f"Error: {e}")


def main():
    """Main entry point for prediction script."""
    parser = argparse.ArgumentParser(
        description="Predict news category for Kannada text"
    )
    
    parser.add_argument(
        '--text',
        type=str,
        default=None,
        help='Kannada text to classify'
    )
    
    parser.add_argument(
        '--interactive',
        action='store_true',
        help='Run in interactive mode'
    )
    
    parser.add_argument(
        '--model_path',
        type=str,
        default=None,
        help='Path to trained model (auto-detected if not specified)'
    )
    
    parser.add_argument(
        '--model_type',
        type=str,
        default='primary',
        choices=['primary', 'baseline'],
        help='Model type to use for auto-detection'
    )
    
    parser.add_argument(
        '--no_probabilities',
        action='store_true',
        help='Hide probability distribution in output'
    )
    
    args = parser.parse_args()
    
    # Find model
    model_path = args.model_path
    if model_path is None:
        model_path = find_latest_model(args.model_type)
        if model_path is None:
            logger.error("No trained model found. Please train a model first using train.py")
            logger.error("Or specify model path with --model_path")
            sys.exit(1)
        logger.info(f"Auto-detected model: {model_path}")
    
    # Initialize classifier
    classifier = KannadaNewsClassifier(model_path)
    
    # Run in appropriate mode
    if args.interactive:
        run_interactive_mode(classifier)
    elif args.text:
        classifier.print_prediction(args.text, show_probabilities=not args.no_probabilities)
    else:
        # Demo with example texts
        print("\n" + "="*60)
        print("Running demo with example Kannada texts...")
        print("="*60)
        
        example_texts = [
            "ಚಲನಚಿತ್ರ ನಟ ಪ್ರಸಿದ್ಧ ನಟರು ಹೊಸ ಚಿತ್ರದಲ್ಲಿ ನಟಿಸುತ್ತಿದ್ದಾರೆ",  # Entertainment
            "ಕರ್ನಾಟಕ ಕ್ರಿಕೆಟ್ ತಂಡ ಇಂದು ಪಂದ್ಯ ಗೆದ್ದಿದೆ",  # Sports
            "ಹೊಸ ತಂತ್ರಜ್ಞಾನ ಕಂಪನಿ ಬೆಂಗಳೂರಿನಲ್ಲಿ ಪ್ರಾರಂಭವಾಗಿದೆ",  # Technology
        ]
        
        for text in example_texts:
            classifier.print_prediction(text, show_probabilities=True)


if __name__ == "__main__":
    main()
