"""
Kannada text utilities I wrote while learning about Unicode.
Nothing fancy - just helper functions I needed for debugging.

Useful for checking if text is actually Kannada vs English/Kanglish.
"""

import re
from typing import Dict, List


def is_kannada_char(char: str) -> bool:
    """
    Check if a character is in Kannada Unicode block (U+0C80–U+0CFF).
    
    I wrote this while debugging why my model was confusing 
    English loanwords in Kannada text. Turns out the tokenizer
    handles mixed scripts fine, but this helped me understand 
    the data better.
    """
    if len(char) != 1:
        return False
    code_point = ord(char)
    # Kannada block: U+0C80 to U+0CFF
    return 0x0C80 <= code_point <= 0x0CFF


def kannada_script_ratio(text: str) -> float:
    """
    Calculate what percentage of characters are Kannada script.
    
    Returns 0.0 to 1.0. Useful for detecting code-mixed text.
    
    Example:
        >>> kannada_script_ratio("ನಮಸ್ತೆ world")
        0.6  # 6/10 chars are Kannada
    """
    if not text:
        return 0.0
    
    kannada_count = sum(1 for char in text if is_kannada_char(char))
    # Only count letters, ignore spaces/punctuation
    letter_count = sum(1 for char in text if char.isalpha())
    
    if letter_count == 0:
        return 0.0
    
    return kannada_count / letter_count


def analyze_text_script(text: str) -> Dict:
    """
    Quick analysis of what scripts are present in text.
    
    I use this to debug my dataset - sometimes I find English
    articles mislabeled as Kannada in the corpus.
    """
    kannada_chars = []
    latin_chars = []
    other_chars = []
    
    for char in text:
        if is_kannada_char(char):
            kannada_chars.append(char)
        elif char.isalpha() and ord(char) < 128:
            latin_chars.append(char)
        elif char.isalpha():
            other_chars.append(char)
    
    return {
        'kannada_ratio': len(kannada_chars) / len(text) if text else 0,
        'latin_ratio': len(latin_chars) / len(text) if text else 0,
        'other_ratio': len(other_chars) / len(text) if text else 0,
        'is_primarily_kannada': len(kannada_chars) > len(latin_chars),
        'kannada_count': len(kannada_chars),
        'latin_count': len(latin_chars)
    }


def get_sample_kannada_words() -> List[str]:
    """
    Sample words I use for quick tokenizer tests.
    
    TODO: expand this with more domain-specific words once
    I collect more sports/tech vocabulary lists
    """
    return [
        "ಕರ್ನಾಟಕ",      # Karnataka - always works
        "ಬೆಂಗಳೂರು",     # Bangalore - common in tech articles
        "ಕ್ರಿಕೆಟ್",     # Cricket - sports category
        "ಚಲನಚಿತ್ರ",     # Movie - entertainment
        "ತಂತ್ರಜ್ಞಾನ",   # Technology
        "iphone",        # English loanword - interesting to see tokenization
    ]


# Quick test when running this file directly
if __name__ == "__main__":
    test_texts = [
        "ಕರ್ನಾಟಕ ಕ್ರಿಕೆಟ್ ತಂಡ ಗೆದ್ದಿದೆ",  # Pure Kannada
        "Karnataka team won",              # Pure English
        "ಕರ್ನಾಟಕ team ಗೆದ್ದಿದೆ",          # Mixed
    ]
    
    print("Testing my Kannada utils:")
    for text in test_texts:
        analysis = analyze_text_script(text)
        print(f"\nText: {text}")
        print(f"  Kannada ratio: {analysis['kannada_ratio']:.2%}")
        print(f"  Primarily Kannada? {analysis['is_primarily_kannada']}")
