"""Train the siren detector."""

from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from .audio_features import DEFAULT_CONFIG
from .dataset import make_dataset
from .model import build_model


def _steps_per_epoch(n_examples: int, batch_size: int) -> int:
    return max(1, n_examples // batch_size)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, type=Path, help="cache dir from prepare_dataset.py")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hard-negative-weight", type=float, default=1.5,
                   help="loss multiplier for confusable negative classes")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    tf.random.set_seed(args.seed)
    np.random.seed(args.seed)

    train_ds, n_train = make_dataset(
        args.data / "train.csv", args.data, args.batch_size,
        augment=True, seed=args.seed,
        upweight_hard_negatives=args.hard_negative_weight,
    )
    val_ds, n_val = make_dataset(
        args.data / "val.csv", args.data, args.batch_size,
        augment=False, seed=args.seed + 1,
    )

    model = build_model(DEFAULT_CONFIG)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(args.lr),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="acc")],
    )
    model.summary()

    ckpt_path = args.out / "best.weights.h5"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            str(ckpt_path), monitor="val_acc", mode="max",
            save_best_only=True, save_weights_only=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_acc", mode="max", patience=8, restore_best_weights=True,
        ),
        tf.keras.callbacks.CSVLogger(str(args.out / "history.csv")),
    ]

    val_steps = _steps_per_epoch(n_val, args.batch_size)
    train_steps = _steps_per_epoch(n_train, args.batch_size)
    model.fit(
        train_ds.map(lambda x, y, w: (x, y, w)),
        validation_data=val_ds.map(lambda x, y, w: (x, y)),
        steps_per_epoch=train_steps,
        validation_steps=val_steps,
        epochs=args.epochs,
        callbacks=callbacks,
    )

    model.save(args.out / "model.keras")
    with open(args.out / "config.json", "w") as fh:
        json.dump({"sample_rate": DEFAULT_CONFIG.sample_rate,
                   "n_mels": DEFAULT_CONFIG.n_mels,
                   "n_frames": DEFAULT_CONFIG.n_frames,
                   "window_s": DEFAULT_CONFIG.window_s}, fh, indent=2)


if __name__ == "__main__":
    main()
