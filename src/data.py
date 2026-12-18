"""Data loading and preprocessing utilities."""

from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image

from src.config import IMAGE_SIZE


def load_and_preprocess_image(
    image_path: str | Path,
    target_size: Tuple[int, int] = IMAGE_SIZE,
) -> np.ndarray:
    """Load an image, convert to RGB, resize, and normalize to [0, 1]."""
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")

    with Image.open(path) as img:
        img = img.convert("RGB").resize(target_size)
        array = np.asarray(img, dtype=np.float32) / 255.0

    return array
