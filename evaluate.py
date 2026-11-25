"""Evaluate the trained model on the held-out test split and save metrics.json.

Usage:
    python evaluate.py                                   # group-aware test split
    python evaluate.py --test-dir path/to/OriginalTest   # external folder (class subfolders)
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score, roc_auc_score)

from train import CLASS_NAMES, make_ds


def folder_df(root):
    rows = [(os.path.join(root, c, f), c) for c in CLASS_NAMES
            for f in sorted(os.listdir(os.path.join(root, c)))
            if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    return pd.DataFrame(rows, columns=["path", "label"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="artifacts/model.keras")
    ap.add_argument("--splits", default="artifacts/splits.csv")
    ap.add_argument("--test-dir", default=None)
    ap.add_argument("--out", default="artifacts/metrics.json")
    args = ap.parse_args()

    if args.test_dir:
        df, source = folder_df(args.test_dir), f"external:{args.test_dir}"
    else:
        df = pd.read_csv(args.splits)
        df, source = df[df.split == "test"], "group-aware test split"

    model = tf.keras.models.load_model(args.model)
    proba = model.predict(make_ds(df, 64, False), verbose=1)
    y_true = df["label"].map({c: i for i, c in enumerate(CLASS_NAMES)}).values
    y_pred = proba.argmax(1)

    metrics = {
        "test_source": source,
        "n_test": int(len(df)),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "roc_auc_ovr": roc_auc_score(y_true, proba, multi_class="ovr"),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=range(4)).tolist(),
        "report": classification_report(y_true, y_pred, target_names=CLASS_NAMES,
                                        output_dict=True, zero_division=0),
    }
    with open(args.out, "w") as fh:
        json.dump(metrics, fh, indent=2)
    print(json.dumps({k: metrics[k] for k in ["test_source", "n_test", "accuracy",
                                               "balanced_accuracy", "macro_f1", "roc_auc_ovr"]}, indent=2))


if __name__ == "__main__":
    main()
