// Fixed-point log-mel pipeline. Designed to be readable rather than maximally
// fast — RP2040 at 133 MHz processes one 1 s window in well under 100 ms,
// dominated by 98 × 512-pt FFTs. Buffers are statically allocated.

#include "mfcc.h"

#include <math.h>
#include <string.h>
#include <algorithm>

namespace siren {
namespace {

float hann[kFrameLen];
float mel_filters[kNumMel][kFftSize / 2 + 1];
int   mel_filter_lo[kNumMel];
int   mel_filter_hi[kNumMel];

float frame_buf[kFftSize];
float spec_re[kFftSize];
float spec_im[kFftSize];

float g_input_scale = 1.0f;
int   g_input_zp = 0;

inline float hz_to_mel(float hz) { return 2595.0f * log10f(1.0f + hz / 700.0f); }
inline float mel_to_hz(float m)  { return 700.0f * (powf(10.0f, m / 2595.0f) - 1.0f); }

// Iterative radix-2 Cooley–Tukey FFT, in-place on parallel re/im buffers.
void fft(float *re, float *im, int n) {
    int j = 0;
    for (int i = 1; i < n; ++i) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            std::swap(re[i], re[j]);
            std::swap(im[i], im[j]);
        }
    }
    for (int len = 2; len <= n; len <<= 1) {
        float ang = -2.0f * 3.14159265358979323846f / (float)len;
        float wlen_re = cosf(ang);
        float wlen_im = sinf(ang);
        for (int i = 0; i < n; i += len) {
            float w_re = 1.0f, w_im = 0.0f;
            for (int k = 0; k < len / 2; ++k) {
                float u_re = re[i + k];
                float u_im = im[i + k];
                float v_re = re[i + k + len / 2] * w_re - im[i + k + len / 2] * w_im;
                float v_im = re[i + k + len / 2] * w_im + im[i + k + len / 2] * w_re;
                re[i + k]            = u_re + v_re;
                im[i + k]            = u_im + v_im;
                re[i + k + len / 2]  = u_re - v_re;
                im[i + k + len / 2]  = u_im - v_im;
                float nw_re = w_re * wlen_re - w_im * wlen_im;
                w_im        = w_re * wlen_im + w_im * wlen_re;
                w_re        = nw_re;
            }
        }
    }
}

void build_mel_filterbank(float fmin, float fmax) {
    const int n_bins = kFftSize / 2 + 1;
    float mel_lo = hz_to_mel(fmin);
    float mel_hi = hz_to_mel(fmax);
    float points[kNumMel + 2];
    for (int i = 0; i < kNumMel + 2; ++i) {
        float m = mel_lo + (mel_hi - mel_lo) * (float)i / (float)(kNumMel + 1);
        points[i] = mel_to_hz(m) * (float)kFftSize / (float)kSampleRate;
    }
    for (int m = 0; m < kNumMel; ++m) {
        float left   = points[m];
        float center = points[m + 1];
        float right  = points[m + 2];
        mel_filter_lo[m] = std::max(0, (int)floorf(left));
        mel_filter_hi[m] = std::min(n_bins - 1, (int)ceilf(right));
        for (int k = 0; k < n_bins; ++k) {
            float w = 0.0f;
            if (k >= left && k <= center)  w = (k - left)   / (center - left + 1e-6f);
            else if (k > center && k <= right) w = (right - k) / (right - center + 1e-6f);
            mel_filters[m][k] = w;
        }
    }
}

}  // namespace

void mfcc_init(float input_scale, int input_zero_point) {
    g_input_scale = input_scale;
    g_input_zp    = input_zero_point;
    for (int i = 0; i < kFrameLen; ++i) {
        hann[i] = 0.5f - 0.5f * cosf(2.0f * 3.14159265358979323846f * i / (kFrameLen - 1));
    }
    build_mel_filterbank(125.0f, 7500.0f);
}

static inline int8_t quantize(float v) {
    int q = (int)lrintf(v / g_input_scale) + g_input_zp;
    if (q < -128) q = -128;
    if (q >  127) q =  127;
    return (int8_t)q;
}

void mfcc_compute(const int16_t *pcm, int8_t *out_int8) {
    constexpr float kInt16Scale = 1.0f / 32768.0f;
    for (int frame = 0; frame < kNumFrames; ++frame) {
        const int start = frame * kHopLen;
        for (int i = 0; i < kFrameLen; ++i) {
            spec_re[i] = ((float)pcm[start + i] * kInt16Scale) * hann[i];
            spec_im[i] = 0.0f;
        }
        for (int i = kFrameLen; i < kFftSize; ++i) {
            spec_re[i] = 0.0f;
            spec_im[i] = 0.0f;
        }
        fft(spec_re, spec_im, kFftSize);

        const int n_bins = kFftSize / 2 + 1;
        for (int k = 0; k < n_bins; ++k) {
            float p = spec_re[k] * spec_re[k] + spec_im[k] * spec_im[k];
            spec_re[k] = p;  // reuse buffer for power spectrum
        }
        for (int m = 0; m < kNumMel; ++m) {
            float acc = 0.0f;
            for (int k = mel_filter_lo[m]; k <= mel_filter_hi[m]; ++k) {
                acc += mel_filters[m][k] * spec_re[k];
            }
            float log_mel = logf(acc + 1e-6f);
            out_int8[frame * kNumMel + m] = quantize(log_mel);
        }
    }
}

}  // namespace siren
