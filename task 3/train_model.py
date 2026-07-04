
import os
import pickle
import numpy as np
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Flatten,
    Dense, Dropout, BatchNormalization, Input
)
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ─── CONFIG ───────────────────────────────────────────────────────────────────
PREPROCESSED_DIR = "preprocessed"
MODEL_PATH       = "mask_detector.h5"
IMG_SIZE         = 224
BATCH_SIZE       = 32
EPOCHS           = 30          # EarlyStopping will cut this short if needed
LEARNING_RATE    = 1e-4


# ─── LOAD DATA ────────────────────────────────────────────────────────────────
def load_data(preprocessed_dir: str = PREPROCESSED_DIR):
    X_train = np.load(os.path.join(preprocessed_dir, "X_train.npy"))
    X_test  = np.load(os.path.join(preprocessed_dir, "X_test.npy"))
    y_train = np.load(os.path.join(preprocessed_dir, "y_train.npy"))
    y_test  = np.load(os.path.join(preprocessed_dir, "y_test.npy"))
    with open(os.path.join(preprocessed_dir, "label_binarizer.pkl"), "rb") as f:
        lb = pickle.load(f)
    return X_train, X_test, y_train, y_test, lb


# ─── MODEL ARCHITECTURE ───────────────────────────────────────────────────────
def build_model(num_classes: int = 2) -> Sequential:
    model = Sequential([
        Input(shape=(IMG_SIZE, IMG_SIZE, 3)),

        # Block 1
        Conv2D(32, (3, 3), activation="relu", padding="same"),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),

        # Block 2
        Conv2D(64, (3, 3), activation="relu", padding="same"),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),

        # Block 3 (extra depth for robustness)
        Conv2D(128, (3, 3), activation="relu", padding="same"),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),

        # Classifier head
        Flatten(),
        Dense(128, activation="relu"),
        Dropout(0.5),
        Dense(num_classes, activation="softmax"),
    ], name="MaskDetectorCNN")

    return model


# ─── TRAIN ────────────────────────────────────────────────────────────────────
def train(model: Sequential, X_train, y_train, X_test, y_test):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    # Data augmentation (only on training data)
    aug = ImageDataGenerator(
        rotation_range=20,
        zoom_range=0.15,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.15,
        horizontal_flip=True,
        fill_mode="nearest",
    )

    callbacks = [
        ModelCheckpoint(
            MODEL_PATH, monitor="val_accuracy",
            save_best_only=True, verbose=1
        ),
        EarlyStopping(
            monitor="val_accuracy", patience=7,
            restore_best_weights=True, verbose=1
        ),
        ReduceLROnPlateau(
            monitor="val_loss", factor=0.5,
            patience=3, min_lr=1e-7, verbose=1
        ),
    ]

    steps_per_epoch = max(1, len(X_train) // BATCH_SIZE)

    history = model.fit(
        aug.flow(X_train, y_train, batch_size=BATCH_SIZE),
        steps_per_epoch=steps_per_epoch,
        validation_data=(X_test, y_test),
        epochs=EPOCHS,
        callbacks=callbacks,
    )
    return history


# ─── EVALUATE & PLOT ──────────────────────────────────────────────────────────
def evaluate_and_plot(model: Sequential, X_test, y_test, history):
    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\n  Test Accuracy : {acc * 100:.2f}%")
    print(f"  Test Loss     : {loss:.4f}")

    if acc < 0.90:
        print("  ⚠  Accuracy below 90% — consider more data or longer training.")
    else:
        print("  ✅  Target accuracy (> 90%) achieved!")

    # Plot training curves
    epochs_ran = len(history.history["accuracy"])
    x_axis = range(1, epochs_ran + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(x_axis, history.history["accuracy"],     label="Train")
    axes[0].plot(x_axis, history.history["val_accuracy"], label="Validation")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Accuracy")
    axes[0].legend(); axes[0].grid(True)

    axes[1].plot(x_axis, history.history["loss"],     label="Train")
    axes[1].plot(x_axis, history.history["val_loss"], label="Validation")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Loss")
    axes[1].legend(); axes[1].grid(True)

    plt.suptitle("Face Mask Detector — Training History", fontsize=13)
    plt.tight_layout()
    plt.savefig("training_curves.png", dpi=150)
    print("  Training curves saved → training_curves.png")


# ─── MAIN ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 50)
    print("  STEP 2 & 3 — Model Building & Training")
    print("=" * 50)

    print("\n[1/4] Loading preprocessed data …")
    X_train, X_test, y_train, y_test, lb = load_data()
    num_classes = y_train.shape[1]
    print(f"  Classes: {lb.classes_.tolist()}")

    print("\n[2/4] Building CNN model …")
    model = build_model(num_classes=num_classes)

    print("\n[3/4] Training …")
    history = train(model, X_train, y_train, X_test, y_test)

    print("\n[4/4] Evaluating …")
    evaluate_and_plot(model, X_test, y_test, history)

    print(f"\n✅  Model saved → {MODEL_PATH}")
