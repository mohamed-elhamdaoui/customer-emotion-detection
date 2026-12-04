"""Shared recurrent model architectures, training helpers, and evaluation utilities.

Designed so that Notebook 03 (Keras Embedding) and Notebook 04 (Word2Vec CBOW and Skip-Gram)
share identical recurrent backbones, hyperparameters, callbacks, and evaluation metrics,
isolating the effect of the embedding layer and the recurrent cell (`SimpleRNN` vs `LSTM`).
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

if TYPE_CHECKING:
    import keras

RecurrentType = Literal["SimpleRNN", "LSTM"]

DEFAULT_SEED = 42
DEFAULT_EMBEDDING_DIM = 100
DEFAULT_RECURRENT_UNITS = 64
DEFAULT_DENSE_UNITS = 64
DEFAULT_SPATIAL_DROPOUT = 0.2
DEFAULT_RECURRENT_INPUT_DROPOUT = 0.2
DEFAULT_HEAD_DROPOUT = 0.3
DEFAULT_LEARNING_RATE = 1e-3
DEFAULT_CLIPNORM = 1.0
DEFAULT_BATCH_SIZE = 64
DEFAULT_EVAL_BATCH_SIZE = 250  # divides 2,000 evenly -> avoids partial-batch retracing
DEFAULT_MAX_EPOCHS = 15
DEFAULT_PATIENCE = 3


def _load_keras():
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import keras

    return keras


def set_reproducibility_seed(seed: int = DEFAULT_SEED, *, clear_session: bool = True) -> None:
    """Reset Keras graph state and seed Python, NumPy, and Keras/TensorFlow RNGs."""
    keras = _load_keras()
    if clear_session:
        keras.backend.clear_session()
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    keras.utils.set_random_seed(seed)


def build_recurrent_model(
    *,
    vocab_size: int,
    max_length: int,
    num_classes: int,
    recurrent_type: RecurrentType,
    embedding_dim: int = DEFAULT_EMBEDDING_DIM,
    recurrent_units: int = DEFAULT_RECURRENT_UNITS,
    dense_units: int = DEFAULT_DENSE_UNITS,
    spatial_dropout: float = DEFAULT_SPATIAL_DROPOUT,
    input_dropout: float = DEFAULT_RECURRENT_INPUT_DROPOUT,
    head_dropout: float = DEFAULT_HEAD_DROPOUT,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    clipnorm: float = DEFAULT_CLIPNORM,
    mask_zero: bool = True,
    embedding_matrix: np.ndarray | None = None,
    trainable_embedding: bool = True,
    model_name: str | None = None,
) -> "keras.Model":
    """Build and compile a `SimpleRNN` or `LSTM` emotion classifier.

    - When `embedding_matrix is None` (Notebook 03), embeddings are initialized randomly
      and learned end-to-end.
    - When `embedding_matrix` is provided (Notebook 04 Word2Vec CBOW / Skip-Gram), the
      matrix of shape `(vocab_size, embedding_dim)` initializes the `Embedding` layer and
      is fine-tuned when `trainable_embedding=True`.
    - `mask_zero=True` propagates padding masks (`PAD_INDEX == 0`) so trailing padding
      tokens do not corrupt the final recurrent state.
    """
    keras = _load_keras()
    from keras import layers

    if recurrent_type not in ("SimpleRNN", "LSTM"):
        raise ValueError(f"Unsupported recurrent_type={recurrent_type!r}; expected 'SimpleRNN' or 'LSTM'.")

    if embedding_matrix is not None:
        matrix = np.asarray(embedding_matrix, dtype=np.float32)
        expected_shape = (vocab_size, embedding_dim)
        if matrix.shape != expected_shape:
            raise ValueError(f"embedding_matrix shape {matrix.shape} does not match expected {expected_shape}.")
        embeddings_initializer = keras.initializers.Constant(matrix)
    else:
        embeddings_initializer = "uniform"

    rnn_cls = layers.SimpleRNN if recurrent_type == "SimpleRNN" else layers.LSTM
    name = model_name or f"emotion_{recurrent_type.lower()}"

    model = keras.Sequential(
        [
            layers.Input(shape=(max_length,), dtype="int32", name="token_ids"),
            layers.Embedding(
                input_dim=vocab_size,
                output_dim=embedding_dim,
                embeddings_initializer=embeddings_initializer,
                trainable=trainable_embedding,
                mask_zero=mask_zero,
                name="embedding",
            ),
            layers.SpatialDropout1D(spatial_dropout, name="spatial_dropout"),
            rnn_cls(recurrent_units, dropout=input_dropout, name=recurrent_type.lower()),
            layers.Dense(dense_units, activation="relu", name="dense_hidden"),
            layers.Dropout(head_dropout, name="head_dropout"),
            layers.Dense(num_classes, activation="softmax", name="emotion_probs"),
        ],
        name=name,
    )

    optimizer = keras.optimizers.Adam(learning_rate=learning_rate, clipnorm=clipnorm)
    model.compile(
        optimizer=optimizer,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def make_training_callbacks(
    *,
    patience: int = DEFAULT_PATIENCE,
    monitor: str = "val_loss",
    verbose: int = 1,
) -> list["keras.callbacks.Callback"]:
    """Create standard EarlyStopping callback restoring the best validation epoch."""
    keras = _load_keras()
    return [
        keras.callbacks.EarlyStopping(
            monitor=monitor,
            patience=patience,
            restore_best_weights=True,
            verbose=verbose,
        )
    ]


def predict_probabilities(
    model: "keras.Model",
    X: np.ndarray,
    *,
    batch_size: int = DEFAULT_EVAL_BATCH_SIZE,
) -> np.ndarray:
    """Predict `(N, num_classes)` probability distributions without progress-bar or retracing noise."""
    X_arr = np.asarray(X, dtype=np.int32)
    chunks = [
        np.asarray(model(X_arr[i : i + batch_size], training=False), dtype=np.float32)
        for i in range(0, len(X_arr), batch_size)
    ]
    return np.vstack(chunks) if chunks else np.empty((0, model.output_shape[-1]), dtype=np.float32)


def evaluate_predictions(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    label_names: list[str],
) -> dict[str, Any]:
    """Compute overall and per-class classification metrics plus confusion matrices."""
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_pred_arr = np.asarray(y_proba).argmax(axis=1).astype(np.int64)
    labels = list(range(len(label_names)))

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=labels, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=labels, average="weighted", zero_division=0
    )
    per_p, per_r, per_f1, per_sup = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=labels, average=None, zero_division=0
    )

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=labels)
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    cm_norm_pct = (cm / row_sums * 100.0).round(2)

    per_class = [
        {
            "label_id": int(idx),
            "emotion": label_names[idx],
            "support": int(per_sup[idx]),
            "precision": round(float(per_p[idx]), 4),
            "recall": round(float(per_r[idx]), 4),
            "f1": round(float(per_f1[idx]), 4),
        }
        for idx in labels
    ]

    return {
        "accuracy": round(acc, 4),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_precision": round(float(weighted_p), 4),
        "weighted_recall": round(float(weighted_r), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_percent": cm_norm_pct.tolist(),
    }


def save_experiment_artifacts(
    models_dir: str | Path,
    *,
    experiment_id: str,
    model: "keras.Model",
    history: dict[str, list[float]],
    config: dict[str, Any],
    validation_evaluation: dict[str, Any],
) -> dict[str, Path]:
    """Save a trained `.keras` model and its experiment metadata/metrics JSON."""
    out_dir = Path(models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model_path = out_dir / f"{experiment_id}.keras"
    metadata_path = out_dir / f"{experiment_id}_metadata.json"

    model.save(model_path)

    clean_history = {
        key: [round(float(val), 6) for val in values]
        for key, values in history.items()
    }
    best_epoch = int(np.argmin(history["val_loss"])) + 1 if "val_loss" in history else len(next(iter(history.values()), []))

    payload = {
        "experiment_id": experiment_id,
        "model_file": model_path.name,
        "total_params": int(model.count_params()),
        "best_epoch": best_epoch,
        "epochs_ran": len(history.get("loss", [])),
        "config": config,
        "validation_evaluation": validation_evaluation,
        "history": clean_history,
    }
    metadata_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return {
        "model": model_path,
        "metadata": metadata_path,
    }
