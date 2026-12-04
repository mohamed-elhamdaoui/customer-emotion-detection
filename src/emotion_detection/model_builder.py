"""Shared setup for the SimpleRNN and LSTM experiments."""
import json
import time
from pathlib import Path

import keras
import numpy as np
import pandas as pd
from keras import layers
from sklearn.metrics import classification_report

CONFIG = {
    "seed": 42,
    "embedding_dim": 100,
    "recurrent_units": 64,
    "dropout": 0.3,
    "learning_rate": 0.001,
    "batch_size": 64,
    "max_epochs": 20,
    "patience": 3,
}


def build_model(recurrent_type, num_words, num_classes, max_length):
    recurrent_layer = {"simple_rnn": layers.SimpleRNN, "lstm": layers.LSTM}[recurrent_type]
    model = keras.Sequential([
        keras.Input(shape=(max_length,)),
        layers.Embedding(num_words, CONFIG["embedding_dim"], mask_zero=True),
        recurrent_layer(CONFIG["recurrent_units"]),
        layers.Dropout(CONFIG["dropout"]),
        layers.Dense(num_classes, activation="softmax"),
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(CONFIG["learning_rate"]),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def run_experiment(recurrent_type, root):
    root = Path(root)
    prep_dir = root / "artifacts" / "preprocessing"
    prep = json.loads((prep_dir / "preprocessing_config.json").read_text(encoding="utf-8"))
    labels = json.loads((prep_dir / "label_mapping.json").read_text(encoding="utf-8"))["id_to_label"]
    data = np.load(root / "data" / "processed" / "sequences.npz")
    class_weight = {int(k): v for k, v in prep["class_weight"].items()}

    keras.utils.set_random_seed(CONFIG["seed"])
    model = build_model(recurrent_type, prep["num_words"], prep["num_classes"], prep["max_length"])
    model.summary()

    early_stopping = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=CONFIG["patience"], restore_best_weights=True
    )
    start = time.perf_counter()
    history = model.fit(
        data["x_train"], data["y_train"],
        validation_data=(data["x_validation"], data["y_validation"]),
        epochs=CONFIG["max_epochs"],
        batch_size=CONFIG["batch_size"],
        class_weight=class_weight,
        callbacks=[early_stopping],
    )
    seconds = time.perf_counter() - start
    print(f"Training time: {seconds:.1f} s")

    y_pred = model.predict(data["x_validation"]).argmax(axis=1)
    ids = list(range(prep["num_classes"]))
    names = [labels[str(i)] for i in ids]
    print(classification_report(data["y_validation"], y_pred, labels=ids,
                                target_names=names, digits=4, zero_division=0))
    report = classification_report(data["y_validation"], y_pred, labels=ids,
                                   target_names=names, output_dict=True, zero_division=0)

    name = f"keras_{recurrent_type}"
    models_dir = root / "artifacts" / "models"
    metrics_dir = root / "reports" / "metrics"
    models_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    model.save(models_dir / f"{name}.keras")
    pd.DataFrame(history.history).to_csv(metrics_dir / f"{name}_history.csv", index_label="epoch")
    run = {"config": CONFIG, "training_seconds": seconds,
           "epochs_run": len(history.history["loss"]), "validation_report": report}
    (metrics_dir / f"{name}_run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
    return history
