"""Post-training INT8 quantization → .tflite suitable for tflite-micro."""

from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf

from .dataset import make_dataset


def _representative_dataset(cache_dir: Path, n: int = 200):
    ds, _ = make_dataset(cache_dir / "val.csv", cache_dir, batch_size=1, augment=False)
    it = iter(ds.unbatch().batch(1).take(n))

    def gen():
        for x, _y, _w in it:
            yield [tf.cast(x, tf.float32)]

    return gen


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--data", type=Path, default=None)
    p.add_argument("--samples", type=int, default=200)
    args = p.parse_args()

    cache = args.data or Path("data/cache")
    model = tf.keras.models.load_model(args.run / "model.keras")

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = _representative_dataset(cache, args.samples)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8

    tflite_bytes = converter.convert()
    out_path = args.run / "model_int8.tflite"
    out_path.write_bytes(tflite_bytes)
    print(f"wrote {out_path} ({len(tflite_bytes)} bytes)")

    interp = tf.lite.Interpreter(model_content=tflite_bytes)
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    print("input:", inp["shape"], inp["dtype"], inp["quantization"])
    print("output:", out["shape"], out["dtype"], out["quantization"])


if __name__ == "__main__":
    main()
