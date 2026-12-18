"""Model interface and placeholder prediction logic."""

from pathlib import Path
from typing import Dict

import numpy as np

from src.config import CLASS_NAMES


class CatsDogsClassifier:
    """Production wrapper for the Cats vs Dogs classifier.

    Replace the body of `predict_proba` with your trained PyTorch/TensorFlow
    model inference logic from `catordog.py` / `catordog2.py`.
    """

    def __init__(self, model_path: str | Path | None = None) -> None:
        self.model_path = Path(model_path) if model_path else None
        self.class_names = CLASS_NAMES

    def predict_proba(self, image_array: np.ndarray) -> Dict[str, float]:
        """Return class probabilities for a preprocessed (H, W, 3) image."""
        if image_array.ndim != 3 or image_array.shape[2] != 3:
            raise ValueError(
                f"Expected image shape (H, W, 3), got {image_array.shape}"
            )

        # Deterministic baseline placeholder based on mean pixel intensity
        score = float(np.clip(image_array.mean(), 0.0, 1.0))
        return {
            "cat": round(1.0 - score, 4),
            "dog": round(score, 4),
        }

    def predict(self, image_array: np.ndarray) -> str:
        """Return the predicted class label."""
        probs = self.predict_proba(image_array)
        return max(probs, key=probs.get)
