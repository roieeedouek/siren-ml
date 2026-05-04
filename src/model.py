"""Tiny depthwise-separable CNN for keyword/siren detection.

Heavily inspired by Zhang et al. "Hello Edge: Keyword Spotting on
Microcontrollers" (DS-CNN). Sized so the INT8 .tflite stays under ~25 KB.
"""

import tensorflow as tf
from tensorflow.keras import layers, Model

from .audio_features import FeatureConfig, DEFAULT_CONFIG


def _ds_block(x, filters: int, name: str):
    x = layers.DepthwiseConv2D(
        kernel_size=3, padding="same", use_bias=False, name=f"{name}_dw"
    )(x)
    x = layers.BatchNormalization(name=f"{name}_dw_bn")(x)
    x = layers.ReLU(name=f"{name}_dw_relu")(x)
    x = layers.Conv2D(
        filters, kernel_size=1, padding="same", use_bias=False, name=f"{name}_pw"
    )(x)
    x = layers.BatchNormalization(name=f"{name}_pw_bn")(x)
    x = layers.ReLU(name=f"{name}_pw_relu")(x)
    return x


def build_model(
    cfg: FeatureConfig = DEFAULT_CONFIG,
    base_filters: int = 32,
    num_classes: int = 2,
) -> Model:
    inp = layers.Input(shape=(cfg.n_frames, cfg.n_mels, 1), name="log_mel")

    x = layers.Conv2D(
        base_filters,
        kernel_size=(10, 4),
        strides=(2, 2),
        padding="same",
        use_bias=False,
        name="stem_conv",
    )(inp)
    x = layers.BatchNormalization(name="stem_bn")(x)
    x = layers.ReLU(name="stem_relu")(x)

    x = _ds_block(x, base_filters, "ds1")
    x = _ds_block(x, base_filters, "ds2")
    x = _ds_block(x, base_filters, "ds3")
    x = _ds_block(x, base_filters, "ds4")

    x = layers.GlobalAveragePooling2D(name="gap")(x)
    out = layers.Dense(num_classes, name="logits")(x)

    return Model(inp, out, name="siren_dscnn")
