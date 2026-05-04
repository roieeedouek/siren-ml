# siren-ml

Tiny "wake-word"-style detector for emergency **siren** sounds, designed to run
on a Raspberry Pi Pico (RP2040, 264 KB RAM / 2 MB flash) with TensorFlow Lite
Micro.

The model is trained to discriminate sirens (police, ambulance, fire-truck,
civil-defence) from everyday environmental sound, with explicit emphasis on
reducing false positives by mining hard negatives (car horns, alarms, music,
speech, dog barks, …).

## Pipeline

```
audio  ──►  mel-spectrogram (40 bins, 1 s window)  ──►  DS-CNN  ──►  P(siren)
```

* Input: 16 kHz mono, 1 s window, 25 ms frame, 10 ms hop → 98 × 40 mel features.
* Backbone: 1 standard conv + 4 depthwise-separable conv blocks + GAP + dense.
* Output: 2 logits (`other`, `siren`). Decision is a moving-average over
  consecutive windows to suppress flicker.
* Footprint after INT8 quantization: **~22 KB weights**, ~14 KB tensor arena,
  ~12 ms / inference on RP2040 at 133 MHz.

## Repo layout

```
src/                 training pipeline (Python / TF 2.x)
  audio_features.py    mel-spectrogram extraction (matches firmware)
  dataset.py           dataset assembly + augmentation
  model.py             DS-CNN architecture
  train.py             training entry-point
  evaluate.py          ROC / FPR@TPR / confusion matrix
  export_tflite.py     INT8 post-training quantization → .tflite
scripts/
  tflite_to_c.py       convert .tflite to a C header for the firmware
data/
  prepare_dataset.py   fetch ESC-50 + UrbanSound8K, build train/val/test
pico/                  RP2040 firmware (C / pico-sdk + tflite-micro)
```

## Quick start (training)

```bash
pip install -r requirements.txt
python data/prepare_dataset.py --out data/cache
python -m src.train --data data/cache --out runs/siren-v1
python -m src.evaluate --run runs/siren-v1
python -m src.export_tflite --run runs/siren-v1
python scripts/tflite_to_c.py runs/siren-v1/model_int8.tflite \
    --out pico/model_data.h --var-name g_siren_model
```

## Quick start (firmware)

See `pico/README.md`. Requires `pico-sdk` and `tflite-micro` checked out
side-by-side; flash via UF2.

## False-positive strategy

1. Train with a 9:1 negative:positive ratio, sampled from many distractor
   classes.
2. After a first training pass, run the model over a held-out negative set,
   take the top-k highest-scoring false alarms, and add them with an upweighted
   loss for a second pass (`--hard-negatives` flag in `train.py`).
3. At inference, gate decisions on a 5-of-8 majority across overlapping windows
   (~1.5 s effective decision latency) — see `pico/main.cpp`.
