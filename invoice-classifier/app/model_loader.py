"""
model_loader.py - Loads the trained TF-IDF vectorizer and Logistic Regression
model from disk and exposes a single predict() function used by the API.
"""

import os
import logging
from pathlib import Path
from typing import Tuple

import joblib
import numpy as np

logger = logging.getLogger(__name__)

# Resolve the models/ directory relative to this file, so the app works
# regardless of the working directory it is launched from.
_BASE_DIR = Path(__file__).resolve().parent.parent
_MODELS_DIR = _BASE_DIR / "models"

_VECTORIZER_PATH = _MODELS_DIR / "vectorizer.pkl"
_MODEL_PATH = _MODELS_DIR / "model.pkl"


class ModelNotLoadedError(RuntimeError):
    """Raised when the model or vectorizer files are missing."""


# Module-level singletons — loaded once when the module is first imported.
_vectorizer = None
_model = None


def load_model() -> None:
    """
    Load the vectorizer and classifier from the models/ directory.

    Call this once during application startup (via FastAPI's lifespan hook).
    Raises ModelNotLoadedError if the .pkl files are missing.
    """
    global _vectorizer, _model

    if not _VECTORIZER_PATH.exists():
        raise ModelNotLoadedError(
            f"Vectorizer not found at {_VECTORIZER_PATH}. "
            "Run `python training/train.py` first."
        )
    if not _MODEL_PATH.exists():
        raise ModelNotLoadedError(
            f"Model not found at {_MODEL_PATH}. "
            "Run `python training/train.py` first."
        )

    _vectorizer = joblib.load(_VECTORIZER_PATH)
    _model = joblib.load(_MODEL_PATH)
    logger.info("Vectorizer and model loaded successfully from %s", _MODELS_DIR)


def is_loaded() -> bool:
    """Return True if the model artefacts are in memory."""
    return _vectorizer is not None and _model is not None


def predict(cleaned_text: str) -> Tuple[str, float]:
    """
    Vectorize *cleaned_text* and return (category, confidence).

    Args:
        cleaned_text: Pre-processed (lowercased, stripped) input text.

    Returns:
        Tuple of (predicted_category: str, confidence: float).
        confidence is the probability of the top class, rounded to 4 d.p.

    Raises:
        ModelNotLoadedError: If load_model() has not been called yet.
    """
    if not is_loaded():
        raise ModelNotLoadedError("Model is not loaded. Call load_model() first.")

    # Transform text to TF-IDF feature vector
    X = _vectorizer.transform([cleaned_text])  # shape: (1, n_features)

    # Predicted class label
    category: str = _model.predict(X)[0]

    # Probability of each class — take the max as the confidence score
    probabilities: np.ndarray = _model.predict_proba(X)[0]
    confidence: float = round(float(np.max(probabilities)), 4)

    return category, confidence
