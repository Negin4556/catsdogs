"""Command-line interface for running inference on a single image."""

import argparse
import json
import logging

from src.data import load_and_preprocess_image
from src.model import CatsDogsClassifier

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict whether an image shows a cat or a dog."
    )
    parser.add_argument(
        "--image",
        required=True,
        help="Path to the input image file.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Optional path to a trained model checkpoint.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logger.info("Loading image: %s", args.image)
    image = load_and_preprocess_image(args.image)

    classifier = CatsDogsClassifier(model_path=args.model)
    probabilities = classifier.predict_proba(image)
    label = max(probabilities, key=probabilities.get)

    result = {
        "prediction": label,
        "probabilities": probabilities,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
