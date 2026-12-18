"""Unit tests for preprocessing and model inference."""

import numpy as np
import pytest
from PIL import Image

from src.config import IMAGE_SIZE
from src.data import load_and_preprocess_image
from src.model import CatsDogsClassifier


def test_load_and_preprocess_image(tmp_path):
    img_path = tmp_path / "sample.jpg"
    Image.new("RGB", (100, 80), color=(128, 64, 32)).save(img_path)

    arr = load_and_preprocess_image(img_path)
    assert arr.shape == (IMAGE_SIZE[1], IMAGE_SIZE[0], 3)
    assert arr.dtype == np.float32
    assert 0.0 <= arr.min() <= arr.max() <= 1.0


def test_load_missing_image_raises():
    with pytest.raises(FileNotFoundError):
        load_and_preprocess_image("does_not_exist.jpg")


def test_classifier_predict_and_proba():
    classifier = CatsDogsClassifier()
    dummy_image = np.full((IMAGE_SIZE[1], IMAGE_SIZE[0], 3), 0.8, dtype=np.float32)

    probs = classifier.predict_proba(dummy_image)
    assert set(probs.keys()) == {"cat", "dog"}
    assert pytest.approx(sum(probs.values()), abs=1e-3) == 1.0
    assert classifier.predict(dummy_image) == "dog"


def test_classifier_invalid_shape_raises():
    classifier = CatsDogsClassifier()
    with pytest.raises(ValueError):
        classifier.predict_proba(np.zeros((224, 224), dtype=np.float32))
