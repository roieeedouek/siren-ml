# Pico firmware (RP2040)

Real-time siren detector running on a Raspberry Pi Pico. Reads from a PDM
microphone (default: GPIO 2 = clock, GPIO 3 = data), computes a 40-bin
log-mel spectrogram, runs the INT8 model with TensorFlow Lite Micro, and
asserts an alert pin (default: onboard LED + GPIO 15) when a sliding-window
majority of recent windows score above the calibrated threshold.

## Build

Requires the standard Pico toolchain plus a checkout of `tflite-micro`. The
expected layout:

```
~/pico/
  pico-sdk/
  tflite-micro/        # github.com/tensorflow/tflite-micro
  siren-ml/            # this repo
```

Then:

```bash
export PICO_SDK_PATH=~/pico/pico-sdk
export TFLM_PATH=~/pico/tflite-micro
cd siren-ml/pico
mkdir build && cd build
cmake .. && make -j
# flash siren_detect.uf2
```

You must regenerate `model_data.h` from a trained checkpoint first:

```bash
python scripts/tflite_to_c.py runs/siren-v1/model_int8.tflite \
    --out pico/model_data.h --var-name g_siren_model
```

## Wiring

| Function    | GPIO |
|-------------|------|
| PDM clock   | 2    |
| PDM data    | 3    |
| Alert out   | 15   |
| Status LED  | 25 (onboard) |

Tested with the Adafruit PDM MEMS microphone breakout and the Pimoroni
PDM mic; any 3.3 V PDM mic should work.

## Footprint

* Model weights: ~22 KB (INT8)
* Tensor arena: 16 KB (`kTensorArenaSize`)
* Audio ring buffer: 32 KB (`AUDIO_RING_SAMPLES`)
* Total RAM: ~70 KB, well under the 264 KB available.
* Inference: ~12 ms / window @ 133 MHz; one decision every 500 ms.
