"""
Train a CNN to recognize plate characters (A-Z, 0-9).
Run: python train_cnn_ocr.py
"""
import os
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split

DATA_DIR = "char_dataset"
IMG_SIZE = 32
CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
CHAR_TO_IDX = {c: i for i, c in enumerate(CHARS)}


def load_dataset():
    X, y = [], []
    for char in CHARS:
        folder = os.path.join(DATA_DIR, char)
        if not os.path.isdir(folder):
            continue
        for fname in os.listdir(folder):
            img = cv2.imread(os.path.join(folder, fname),
                             cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            X.append(img)
            y.append(CHAR_TO_IDX[char])
    X = np.array(X, dtype="float32") / 255.0
    X = X.reshape(-1, IMG_SIZE, IMG_SIZE, 1)
    y = np.array(y)
    return X, y


def build_cnn():
    model = models.Sequential([
        layers.Input(shape=(IMG_SIZE, IMG_SIZE, 1)),

        layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(len(CHARS), activation="softmax"),
    ])
    model.compile(optimizer="adam",
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


def main():
    print("[INFO] Loading dataset...")
    X, y = load_dataset()
    print(f"[INFO] Loaded {len(X)} images.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    print("[INFO] Building CNN...")
    model = build_cnn()
    model.summary()

    print("[INFO] Training...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=15,
        batch_size=64,
    )

    loss, acc = model.evaluate(X_test, y_test)
    print(f"\n[RESULT] Test Accuracy: {acc*100:.2f}%")

    model.save("cnn_ocr_model.h5")
    print("[INFO] Model saved as cnn_ocr_model.h5")

    # save training graph
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(10, 4))
        plt.subplot(1, 2, 1)
        plt.plot(history.history["accuracy"], label="train")
        plt.plot(history.history["val_accuracy"], label="val")
        plt.title("CNN OCR Accuracy")
        plt.xlabel("Epoch"); plt.ylabel("Accuracy"); plt.legend()
        plt.subplot(1, 2, 2)
        plt.plot(history.history["loss"], label="train")
        plt.plot(history.history["val_loss"], label="val")
        plt.title("CNN OCR Loss")
        plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.legend()
        plt.tight_layout()
        plt.savefig("eval_data/cnn_training.png", dpi=150)
        print("[INFO] Training graph saved to eval_data/cnn_training.png")
    except Exception as e:
        print(f"[WARN] Could not save graph: {e}")


if __name__ == "__main__":
    main()