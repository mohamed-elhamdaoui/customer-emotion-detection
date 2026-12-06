"""Load the final model and saved preprocessing artifacts, then predict one message."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np

from emotion_detection.model_builder import predict_probabilities
from emotion_detection.preprocessing import (
    OOV_INDEX,
    PAD_INDEX,
    clean_text,
    load_preprocessing_artifacts,
    texts_to_padded_sequences,
)

ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_DIR = ROOT / "artifacts" / "preprocessing"
MODEL_PATH = ROOT / "models" / "final" / "w2v_skipgram_lstm_weighted.keras"

# Configurable display setting. NOT tuned on validation: below this confidence, ask for human review.
REVIEW_THRESHOLD = 0.60

BUSINESS_ACTIONS = {
    "sadness": "Commercial gesture and empathetic reply",
    "joy": "Loyalty offer and review request",
    "love": "Invite to the ambassador programme",
    "anger": "Priority escalation to a senior advisor",
    "fear": "Reassurance and dedicated support",
    "surprise": "Manual analysis and product feedback",
}


class InferenceError(Exception):
    """Raised with a user-readable message when a prediction cannot be made."""


def load_inference_assets(model_path: Path = MODEL_PATH, artifact_dir: Path = ARTIFACT_DIR) -> dict[str, Any]:
    """Load the saved model and preprocessing artifacts. Nothing is re-fitted."""
    for path in (Path(model_path), Path(artifact_dir) / "tokenizer.json", Path(artifact_dir) / "preprocessing_config.json"):
        if not path.exists():
            raise InferenceError(f"Missing required file: {path}")
    import keras

    artifacts = load_preprocessing_artifacts(artifact_dir)
    model = keras.saving.load_model(model_path, compile=False)
    return {"model": model, **artifacts}


def predict_message(text: str, assets: dict[str, Any]) -> dict[str, Any]:
    """Predict the emotion of one message with the same preprocessing as training."""
    if not isinstance(text, str) or not text.strip():
        raise InferenceError("The message is empty. Please type a message.")
    if not clean_text(text).split():
        raise InferenceError("The message has no usable words after cleaning (only symbols, numbers or links).")

    config = assets["config"]
    sequence = texts_to_padded_sequences(
        [text],
        assets["tokenizer"],
        max_length=config["max_length"],
        padding=config["padding"],
        truncating=config["truncating"],
    )
    tokens = sequence[0][sequence[0] != PAD_INDEX]
    oov_share = float(np.mean(tokens == OOV_INDEX)) if len(tokens) else 1.0

    probabilities = predict_probabilities(assets["model"], sequence)[0]
    best = int(np.argmax(probabilities))
    emotion = assets["id_to_label"][best]
    confidence = float(probabilities[best])
    return {
        "emotion": emotion,
        "confidence": confidence,
        "probabilities": {assets["id_to_label"][i]: float(p) for i, p in enumerate(probabilities)},
        "action": BUSINESS_ACTIONS[emotion],
        "oov_share": oov_share,
        "needs_review": confidence < REVIEW_THRESHOLD or oov_share >= 0.5,
    }
