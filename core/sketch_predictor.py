
import json
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "sketch_cnn.keras"
LABELS_PATH = ROOT / "models" / "labels.json"


def load_labels():
    """Load the class labels used during model training."""

    if not LABELS_PATH.exists():
        return [
            "Tree",
            "House",
            "Flower",
            "Bird",
            "Sun",
            "Cloud",
            "Mountain",
            "Moon"
        ]

    with open(LABELS_PATH, "r", encoding="utf-8") as file:
        labels = json.load(file)

    if isinstance(labels, dict):
        try:
            return [
                label for label, index in sorted(
                    labels.items(),
                    key=lambda item: int(item[1])
                )
            ]
        except (ValueError, TypeError):
            return list(labels.keys())

    return labels


def predict_sketch(image):
    """
    Predict the category of a sketch using the trained CNN.

    Returns a dictionary containing:
    available, label, confidence, top3 and message.
    """

    if not MODEL_PATH.exists():
        return {
            "available": False,
            "label": None,
            "confidence": 0.0,
            "top3": [],
            "message": "Sketch CNN model has not been trained yet."
        }

    try:
        import tensorflow as tf

        model = tf.keras.models.load_model(
            MODEL_PATH,
            compile=False
        )

        labels = load_labels()

        # Convert the sketch to grayscale.
        gray = image.convert("L")

        # Match the model's expected input dimensions.
        input_shape = model.input_shape

        if isinstance(input_shape, list):
            input_shape = input_shape[0]

        height = input_shape[1] or 28
        width = input_shape[2] or 28
        channels = input_shape[3] if len(input_shape) == 4 else 1

        gray = gray.resize(
            (width, height),
            Image.Resampling.LANCZOS
        )

        array = np.asarray(gray, dtype=np.float32)

        # The model contains a Rescaling(1./255) layer.
        # Therefore, supply pixel values in the 0–255 range.
        array = np.expand_dims(array, axis=-1)

        if channels == 3:
            array = np.repeat(array, 3, axis=-1)

        array = np.expand_dims(array, axis=0)

        predictions = model.predict(array, verbose=0)[0]

        # Convert probabilities into top predictions.
        top_indices = np.argsort(predictions)[::-1][:3]

        top3 = [
            (
                labels[index],
                float(predictions[index])
            )
            for index in top_indices
            if index < len(labels)
        ]

        if not top3:
            raise ValueError("Model output does not match the class labels.")

        best_index = int(top_indices[0])

        return {
            "available": True,
            "label": labels[best_index],
            "confidence": float(predictions[best_index]),
            "top3": top3,
            "message": "Sketch recognised successfully."
        }

    except Exception as exc:

        return {
            "available": False,
            "label": None,
            "confidence": 0.0,
            "top3": [],
            "message": str(exc)
        }
