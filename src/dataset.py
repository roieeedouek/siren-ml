"""Dataset assembly for siren detection.

Uses ESC-50 (`siren` class is positive; the rest are negatives) and
UrbanSound8K (`siren` is positive; `car_horn`, `jackhammer`, `engine_idling`,
`drilling`, `street_music`, `children_playing`, `dog_bark`, `air_conditioner`
are negatives, with car horn / dog bark / music intentionally over-sampled as
hard distractors).

`prepare_dataset.py` writes 1 s windows as float32 .npy shards plus a CSV
manifest. This module exposes the tf.data pipeline used by `train.py`.
"""

from __future__ import annotations
import csv
from pathlib import Path
from typing import Iterator
import numpy as np
import tensorflow as tf

from .audio_features import FeatureConfig, log_mel_spectrogram, DEFAULT_CONFIG


HARD_NEGATIVE_CLASSES = {"car_horn", "dog_bark", "street_music", "engine_idling"}


def _read_manifest(manifest_csv: Path) -> list[dict]:
    with open(manifest_csv, newline="") as fh:
        return list(csv.DictReader(fh))


def _augment(audio: np.ndarray, rng: np.random.Generator, snr_db_range=(0, 25)) -> np.ndarray:
    """Light-weight waveform augmentation: gain jitter + Gaussian noise."""
    audio = audio * rng.uniform(0.6, 1.0)
    snr_db = rng.uniform(*snr_db_range)
    sig_p = float(np.mean(audio ** 2)) + 1e-9
    noise_p = sig_p / (10 ** (snr_db / 10))
    audio = audio + rng.normal(0.0, np.sqrt(noise_p), size=audio.shape).astype(np.float32)
    peak = np.max(np.abs(audio))
    if peak > 1.0:
        audio = audio / peak
    return audio.astype(np.float32)


def _shift(audio: np.ndarray, rng: np.random.Generator, max_shift=0.1) -> np.ndarray:
    n = len(audio)
    shift = int(rng.uniform(-max_shift, max_shift) * n)
    if shift == 0:
        return audio
    if shift > 0:
        return np.pad(audio, (shift, 0))[:n]
    return np.pad(audio, (0, -shift))[-n:]


def _generator(
    rows: list[dict],
    cache_dir: Path,
    cfg: FeatureConfig,
    augment: bool,
    seed: int,
    sample_weights: dict[str, float] | None,
) -> Iterator[tuple[np.ndarray, int, float]]:
    rng = np.random.default_rng(seed)
    order = list(range(len(rows)))
    while True:
        rng.shuffle(order)
        for i in order:
            row = rows[i]
            audio = np.load(cache_dir / row["path"])
            if augment:
                audio = _shift(audio, rng)
                audio = _augment(audio, rng)
            feat = log_mel_spectrogram(audio, cfg)
            label = int(row["label"])
            w = 1.0
            if sample_weights is not None:
                w = sample_weights.get(row["class"], 1.0)
            yield feat[..., None].astype(np.float32), label, np.float32(w)


def make_dataset(
    manifest_csv: Path,
    cache_dir: Path,
    batch_size: int,
    cfg: FeatureConfig = DEFAULT_CONFIG,
    augment: bool = True,
    seed: int = 0,
    upweight_hard_negatives: float = 1.0,
) -> tf.data.Dataset:
    rows = _read_manifest(manifest_csv)
    sample_weights = None
    if upweight_hard_negatives != 1.0:
        sample_weights = {c: upweight_hard_negatives for c in HARD_NEGATIVE_CLASSES}

    output_signature = (
        tf.TensorSpec(shape=(cfg.n_frames, cfg.n_mels, 1), dtype=tf.float32),
        tf.TensorSpec(shape=(), dtype=tf.int32),
        tf.TensorSpec(shape=(), dtype=tf.float32),
    )

    def gen():
        return _generator(rows, cache_dir, cfg, augment, seed, sample_weights)

    ds = tf.data.Dataset.from_generator(gen, output_signature=output_signature)
    ds = ds.batch(batch_size, drop_remainder=True).prefetch(tf.data.AUTOTUNE)
    return ds, len(rows)
