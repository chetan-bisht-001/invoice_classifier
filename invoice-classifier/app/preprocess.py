"""
preprocess.py - Text preprocessing utilities for invoice classification.

Handles cleaning, normalization, and preparation of raw text before
it is fed into the TF-IDF vectorizer.
"""

import re
import string
from typing import Optional


def clean_text(text: Optional[str]) -> str:
    """
    Clean and normalize a raw invoice/expense text string.

    Steps:
        1. Handle None / empty values.
        2. Lowercase all characters.
        3. Remove special characters and punctuation (keep alphanumerics + spaces).
        4. Collapse multiple whitespace characters into a single space.
        5. Strip leading/trailing whitespace.

    Args:
        text: Raw input string (may be None or empty).

    Returns:
        Cleaned string. Returns an empty string for None/empty input.

    Examples:
        >>> clean_text("AWS monthly cloud hosting bill!!!")
        'aws monthly cloud hosting bill'
        >>> clean_text("  Blue Dart  Courier #Charges  ")
        'blue dart courier charges'
    """
    if not text or not isinstance(text, str):
        return ""

    # Lowercase
    text = text.lower()

    # Remove special characters — keep letters, digits, and spaces
    text = re.sub(r"[^a-z0-9\s]", " ", text)

    # Collapse multiple spaces into one and strip edges
    text = re.sub(r"\s+", " ", text).strip()

    return text


def preprocess_batch(texts: list[Optional[str]]) -> list[str]:
    """
    Apply clean_text to a list of texts.

    Args:
        texts: List of raw text strings.

    Returns:
        List of cleaned strings in the same order.
    """
    return [clean_text(t) for t in texts]
