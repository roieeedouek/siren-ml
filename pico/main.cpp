// Top-level firmware entry point.
//
// Captures audio from the PDM mic, slides a 1 s window with a 0.5 s hop,
// computes log-mel features, runs the INT8 model, and asserts an alert pin
// when at least kAlertHits of the last kAlertWindow scores cross the
// threshold. The threshold is the calibrated value from src/evaluate.py at
// the target true-positive rate (default 0.95).

#include <cstdio>
#include <cstring>

#include "pico/stdlib.h"

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/system_setup.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "audio_capture.h"
#include "mfcc.h"
#include "model_data.h"

namespace {

constexpr uint kPdmClkPin   = 2;
constexpr uint kPdmDataPin  = 3;
constexpr uint kAlertPin    = 15;
constexpr uint kStatusLedPin = PICO_DEFAULT_LED_PIN;

// Sliding-window decision: 5-of-8 majority over consecutive 1 s windows
// stepped by 500 ms ⇒ ~1.5 s decision latency, robust against single
// noisy frames misclassified.
constexpr int kAlertWindow = 8;
constexpr int kAlertHits   = 5;

// Calibrated at training time and pasted here. Update when retraining.
constexpr float kSirenThreshold = 0.65f;

// 16 KB tensor arena. Sized empirically from the DS-CNN; bump if
// AllocateTensors() fails.
constexpr int kTensorArenaSize = 16 * 1024;
alignas(16) uint8_t tensor_arena[kTensorArenaSize];

int16_t pcm_window[siren::kClipSamples];
int8_t  feature_buf[siren::kNumFrames * siren::kNumMel];

bool decision_history[kAlertWindow] = {};
int  decision_idx = 0;

}  // namespace

static void set_alert(bool on) {
    gpio_put(kAlertPin, on);
    gpio_put(kStatusLedPin, on);
}

int main() {
    stdio_init_all();

    gpio_init(kAlertPin);     gpio_set_dir(kAlertPin, GPIO_OUT);
    gpio_init(kStatusLedPin); gpio_set_dir(kStatusLedPin, GPIO_OUT);
    set_alert(false);

    siren::audio_init(kPdmClkPin, kPdmDataPin);

    const tflite::Model *model = tflite::GetModel(g_siren_model);
    if (model->version() != TFLITE_SCHEMA_VERSION) {
        printf("model schema mismatch: %u vs %u\n",
               model->version(), TFLITE_SCHEMA_VERSION);
        return 1;
    }

    // Only the ops actually used by the DS-CNN. Keeps the binary lean.
    tflite::MicroMutableOpResolver<8> resolver;
    resolver.AddConv2D();
    resolver.AddDepthwiseConv2D();
    resolver.AddRelu();
    resolver.AddMean();         // GlobalAveragePooling2D lowers to MEAN
    resolver.AddFullyConnected();
    resolver.AddSoftmax();
    resolver.AddReshape();
    resolver.AddQuantize();

    tflite::MicroInterpreter interpreter(
        model, resolver, tensor_arena, kTensorArenaSize);
    if (interpreter.AllocateTensors() != kTfLiteOk) {
        printf("AllocateTensors failed\n");
        return 1;
    }

    TfLiteTensor *input  = interpreter.input(0);
    TfLiteTensor *output = interpreter.output(0);
    siren::mfcc_init(input->params.scale, input->params.zero_point);

    // Wait for the audio ring to fill enough for the first window.
    while (siren::audio_available() < (size_t)siren::kClipSamples) {
        sleep_ms(10);
    }
    siren::audio_pop(pcm_window, siren::kClipSamples);

    constexpr int kHopSamples = siren::kSampleRate / 2;  // 0.5 s

    while (true) {
        while (siren::audio_available() < (size_t)kHopSamples) {
            sleep_ms(5);
        }
        // Slide the 1 s window forward by 0.5 s.
        memmove(pcm_window, pcm_window + kHopSamples,
                (siren::kClipSamples - kHopSamples) * sizeof(int16_t));
        siren::audio_pop(pcm_window + (siren::kClipSamples - kHopSamples),
                         kHopSamples);

        siren::mfcc_compute(pcm_window, feature_buf);
        memcpy(input->data.int8, feature_buf, sizeof(feature_buf));

        if (interpreter.Invoke() != kTfLiteOk) {
            printf("invoke failed\n");
            continue;
        }

        // Output is int8 with quantization params; convert class-1 logit to
        // a probability via softmax over the two outputs.
        const int8_t *logits = output->data.int8;
        const float scale = output->params.scale;
        const int   zp    = output->params.zero_point;
        float l0 = (logits[0] - zp) * scale;
        float l1 = (logits[1] - zp) * scale;
        float p_siren = 1.0f / (1.0f + expf(l0 - l1));

        bool above = p_siren >= kSirenThreshold;
        decision_history[decision_idx] = above;
        decision_idx = (decision_idx + 1) % kAlertWindow;

        int hits = 0;
        for (bool b : decision_history) if (b) ++hits;
        set_alert(hits >= kAlertHits);

        printf("p=%.3f hits=%d/%d %s\n", p_siren, hits, kAlertWindow,
               hits >= kAlertHits ? "ALERT" : "");
    }
}
