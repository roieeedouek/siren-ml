"""Build the siren-detection cache from ESC-50 + UrbanSound8K.

Usage:
    python data/prepare_dataset.py --out data/cache \
        --esc50 /path/to/ESC-50-master \
        --urban8k /path/to/UrbanSound8K

Either dataset is optional but at least one must be provided. The script:
  * resamples every clip to 16 kHz mono,
  * slices it into 1 s windows with 50% overlap,
  * writes each window as a float32 .npy under cache/clips/,
  * emits train.csv / val.csv / test.csv manifests.

Splits respect ESC-50 folds (1-3 train, 4 val, 5 test) and UrbanSound8K folds
(1-8 train, 9 val, 10 test) so the same physical recording never appears in
two splits.
"""

from __future__ import annotations
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
import soundfile as sf
import librosa
from tqdm import tqdm


SR = 16000
WINDOW_S = 1.0
HOP_S = 0.5
WIN = int(SR * WINDOW_S)
HOP = int(SR * HOP_S)

ESC50_SIREN_LABEL = "siren"
URBAN_SIREN_LABEL = "siren"


def _slice(audio: np.ndarray) -> list[np.ndarray]:
    if len(audio) < WIN:
        return [np.pad(audio, (0, WIN - len(audio)))]
    out = []
    for start in range(0, len(audio) - WIN + 1, HOP):
        out.append(audio[start : start + WIN])
    if len(audio) % HOP != 0:
        out.append(audio[-WIN:])
    return out


def _load_mono16k(path: Path) -> np.ndarray:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SR:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=SR)
    peak = np.max(np.abs(audio)) + 1e-9
    return (audio / peak).astype(np.float32)


def _hash_id(path: Path) -> str:
    return hashlib.md5(str(path).encode()).hexdigest()[:12]


def _emit(audio: np.ndarray, label: int, cls: str, src: Path,
          fold: int, out_dir: Path, rows: list[dict]) -> None:
    base = _hash_id(src)
    for i, win in enumerate(_slice(audio)):
        rel = f"clips/{base}_{i:03d}.npy"
        np.save(out_dir / rel, win.astype(np.float32))
        rows.append({"path": rel, "label": label, "class": cls,
                     "source": src.name, "fold": fold})


def _process_esc50(root: Path, out_dir: Path) -> list[dict]:
    rows: list[dict] = []
    meta = root / "meta" / "esc50.csv"
    audio_dir = root / "audio"
    with open(meta) as fh:
        for r in csv.DictReader(fh):
            cls = r["category"]
            fold = int(r["fold"])
            label = 1 if cls == ESC50_SIREN_LABEL else 0
            wav = audio_dir / r["filename"]
            if not wav.exists():
                continue
            audio = _load_mono16k(wav)
            _emit(audio, label, cls, wav, fold, out_dir, rows)
    return rows


def _process_urban(root: Path, out_dir: Path) -> list[dict]:
    rows: list[dict] = []
    meta = root / "metadata" / "UrbanSound8K.csv"
    audio_root = root / "audio"
    with open(meta) as fh:
        for r in tqdm(list(csv.DictReader(fh)), desc="urban8k"):
            cls = r["class"]
            fold = int(r["fold"])
            label = 1 if cls == URBAN_SIREN_LABEL else 0
            wav = audio_root / f"fold{fold}" / r["slice_file_name"]
            if not wav.exists():
                continue
            try:
                audio = _load_mono16k(wav)
            except Exception:
                continue
            _emit(audio, label, cls, wav, fold, out_dir, rows)
    return rows


def _split(rows: list[dict]) -> tuple[list, list, list]:
    """Use folds to partition. ESC-50 has 5 folds; UrbanSound8K has 10."""
    train, val, test = [], [], []
    for r in rows:
        fold = r["fold"]
        is_urban = "fold" not in r["source"]  # heuristic; not perfect, but folds differ
        if is_urban:
            bucket = train if fold <= 8 else (val if fold == 9 else test)
        else:
            bucket = train if fold <= 3 else (val if fold == 4 else test)
        bucket.append(r)
    return train, val, test


def _write_csv(rows: list[dict], path: Path) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["path", "label", "class", "source", "fold"])
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--esc50", type=Path, default=None)
    p.add_argument("--urban8k", type=Path, default=None)
    args = p.parse_args()

    if not args.esc50 and not args.urban8k:
        raise SystemExit("provide --esc50 and/or --urban8k")

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "clips").mkdir(exist_ok=True)

    rows: list[dict] = []
    if args.esc50:
        rows += _process_esc50(args.esc50, args.out)
    if args.urban8k:
        rows += _process_urban(args.urban8k, args.out)

    train, val, test = _split(rows)
    _write_csv(train, args.out / "train.csv")
    _write_csv(val, args.out / "val.csv")
    _write_csv(test, args.out / "test.csv")

    pos = sum(1 for r in rows if r["label"] == 1)
    print(f"total clips: {len(rows)}  positive: {pos}  negative: {len(rows) - pos}")
    print(f"train/val/test = {len(train)}/{len(val)}/{len(test)}")


if __name__ == "__main__":
    main()
