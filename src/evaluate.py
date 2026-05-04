"""Evaluate a trained checkpoint: ROC, FPR @ fixed TPR, confusion matrix."""

from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    classification_report,
)

from .dataset import make_dataset


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--data", type=Path, default=None)
    p.add_argument("--target-tpr", type=float, default=0.95)
    args = p.parse_args()

    cache = args.data or args.run.parent.parent / "data" / "cache"
    model = tf.keras.models.load_model(args.run / "model.keras")

    test_ds, _ = make_dataset(cache / "test.csv", cache, batch_size=64, augment=False)
    y_true, y_score = [], []
    for x, y, _w in test_ds.unbatch().batch(128):
        logits = model(x, training=False).numpy()
        probs = tf.nn.softmax(logits, axis=-1).numpy()[:, 1]
        y_true.append(y.numpy())
        y_score.append(probs)
    y_true = np.concatenate(y_true)
    y_score = np.concatenate(y_score)

    auc = roc_auc_score(y_true, y_score)
    fpr, tpr, thr = roc_curve(y_true, y_score)
    idx = int(np.argmin(np.abs(tpr - args.target_tpr)))
    chosen_thr = float(thr[idx])
    fpr_at = float(fpr[idx])

    y_pred = (y_score >= chosen_thr).astype(int)
    cm = confusion_matrix(y_true, y_pred).tolist()
    report = classification_report(y_true, y_pred, target_names=["other", "siren"], digits=4)

    out = {
        "auc": float(auc),
        "target_tpr": args.target_tpr,
        "threshold": chosen_thr,
        "fpr_at_target_tpr": fpr_at,
        "confusion_matrix": cm,
    }
    print(json.dumps(out, indent=2))
    print(report)
    with open(args.run / "eval.json", "w") as fh:
        json.dump(out, fh, indent=2)
    with open(args.run / "eval_report.txt", "w") as fh:
        fh.write(report)


if __name__ == "__main__":
    main()
