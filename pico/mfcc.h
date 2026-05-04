// Fixed-point log-mel feature extractor matching src/audio_features.py.
//
// Sample rate         : 16000 Hz
// Window length       : 25 ms (400 samples)
// Hop length          : 10 ms (160 samples)
// FFT size            : 512
// Mel bins            : 40, 125 Hz – 7500 Hz
// Output frames/clip  : 98 (≈ 1 s)
// Output dtype        : int8 (already quantized to model input scale/zp)

#pragma once
#include <cstdint>
#include <cstddef>

namespace siren {

constexpr int kSampleRate = 16000;
constexpr int kFrameLen   = 400;
constexpr int kHopLen     = 160;
constexpr int kFftSize    = 512;
constexpr int kNumMel     = 40;
constexpr int kNumFrames  = 98;
constexpr int kClipSamples = 16000;  // 1 s

void mfcc_init(float input_scale, int input_zero_point);

// Compute log-mel features for one window of `kClipSamples` int16 PCM samples
// and write them as int8, layout [frames, mels, 1] matching the model input.
void mfcc_compute(const int16_t *pcm, int8_t *out_int8);

}  // namespace siren
