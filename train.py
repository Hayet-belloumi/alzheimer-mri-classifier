"""Train a MobileNetV2 Alzheimer MRI classifier (two-phase transfer learning).

Uses the group-aware split from split.py (no near-duplicate leakage between
train/val/test). Saves the model and training history to artifacts/.

Usage:
    python split.py
    python train.py --epochs-head 5 --epochs-ft 15
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight

CLASS_NAMES = ["NonDemented", "VeryMildDemented", "MildDemented", "ModerateDemented"]
IMG_SIZE = 224
AUTOTUNE = tf.data.AUTOTUNE


def make_ds(df, batch, training):
    labels = df["label"].map({c: i for i, c in enumerate(CLASS_NAMES)}).values
    ds = tf.data.Dataset.from_tensor_slices((df["path"].values, labels))
    if training:
        ds = ds.shuffle(len(df), seed=42, reshuffle_each_iteration=True)

    def load(path, y):
        img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
        img = tf.image.resize(img, (IMG_SIZE, IMG_SIZE))
        return img, tf.one_hot(y, len(CLASS_NAMES))

    return ds.map(load, num_parallel_calls=AUTOTUNE).batch(batch).prefetch(AUTOTUNE)


def build_model():
    # Mild, anatomy-preserving augmentation (brain MRI: no strong shear/rotation)
    augment = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.03),
        tf.keras.layers.RandomZoom(0.08),
        tf.keras.layers.RandomContrast(0.1),
    ], name="augment")
    base = tf.keras.applications.MobileNetV2(include_top=False, weights="imagenet",
                                             input_shape=(IMG_SIZE, IMG_SIZE, 3))
    base.trainable = False
    inp = tf.keras.Input((IMG_SIZE, IMG_SIZE, 3))
    x = augment(inp)
    x = tf.keras.layers.Rescaling(1 / 127.5, offset=-1, name="preprocess")(x)  # MobileNetV2 expects [-1,1]
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    out = tf.keras.layers.Dense(len(CLASS_NAMES), activation="softmax")(x)
    return tf.keras.Model(inp, out), base


def compile_model(model, lr):
    model.compile(optimizer=tf.keras.optimizers.Adam(lr),
                  loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
                  metrics=["accuracy", tf.keras.metrics.AUC(name="auc")])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="artifacts/splits.csv")
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--epochs-head", type=int, default=5)
    ap.add_argument("--epochs-ft", type=int, default=15)
    ap.add_argument("--unfreeze", type=int, default=40, help="last N base layers to fine-tune")
    args = ap.parse_args()

    tf.keras.utils.set_random_seed(42)
    df = pd.read_csv(args.splits)
    tr, va = df[df.split == "train"], df[df.split == "val"]
    train_ds, val_ds = make_ds(tr, args.batch, True), make_ds(va, args.batch, False)

    y = tr["label"].map({c: i for i, c in enumerate(CLASS_NAMES)}).values
    cw = dict(enumerate(compute_class_weight("balanced", classes=np.arange(4), y=y)))

    model, base = build_model()
    os.makedirs(args.out, exist_ok=True)
    ckpt = os.path.join(args.out, "model.keras")
    cbs = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-7),
        tf.keras.callbacks.ModelCheckpoint(ckpt, monitor="val_loss", save_best_only=True),
    ]

    # Phase 1: train the head only
    compile_model(model, 1e-3)
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs_head,
                   class_weight=cw, callbacks=cbs)

    # Phase 2: fine-tune the top of the backbone (BatchNorm layers stay frozen)
    base.trainable = True
    for layer in base.layers[:-args.unfreeze]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
    compile_model(model, 1e-5)
    h2 = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs_ft,
                   class_weight=cw, callbacks=cbs)

    history = {k: h1.history[k] + h2.history.get(k, []) for k in h1.history}
    history["phase2_start_epoch"] = len(h1.history["loss"])
    with open(os.path.join(args.out, "history.json"), "w") as fh:
        json.dump(history, fh, indent=2)
    with open(os.path.join(args.out, "config.json"), "w") as fh:
        json.dump({"model_path": ckpt, "class_names": CLASS_NAMES, "img_size": IMG_SIZE,
                   "preprocessing": "in_model"}, fh, indent=2)
    print(f"Saved model -> {ckpt}")


if __name__ == "__main__":
    main()
