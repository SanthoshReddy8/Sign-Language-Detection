import json

import keras
import numpy as np

import config
from src.preprocessing import load_dataset, split_dataset, split_takes


def build_model():
    model = keras.Sequential([
        keras.layers.Input(shape=(config.SEQUENCE_LENGTH, config.NUM_FEATURES)),
        keras.layers.LSTM(64, return_sequences=True),
        keras.layers.LSTM(64),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(32, activation="relu"),
        keras.layers.Dense(len(config.ACTIONS), activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def main():
    keras.utils.set_random_seed(config.RANDOM_SEED)
    X, y, sessions = load_dataset()
    missing = [action for label, action in enumerate(config.ACTIONS) if not np.any(y == label)]
    if missing:
        raise SystemExit(f"No recordings for: {', '.join(missing)}. Run: python -m src.data_collection")
    X_train, X_test, y_train, y_test = split_dataset(X, y, sessions)
    fit, validation = split_takes(y_train, 0.2)

    model = build_model()
    model.summary()
    model.fit(
        X_train[fit], y_train[fit],
        validation_data=(X_train[validation], y_train[validation]),
        epochs=config.EPOCHS,
        batch_size=config.BATCH_SIZE,
        callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)],
    )

    _, accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test accuracy: {accuracy:.2%} on {len(y_test)} held-out sequences")

    config.MODEL_PATH.parent.mkdir(exist_ok=True)
    model.save(config.MODEL_PATH)
    metadata = config.MODEL_PATH.with_suffix(".json")
    metadata.write_text(json.dumps(config.model_settings(), indent=2) + "\n", encoding="utf-8")
    print(f"Saved model to {config.MODEL_PATH}")


if __name__ == "__main__":
    main()
