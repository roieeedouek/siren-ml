// PDM microphone capture for the RP2040.
//
// Uses a PIO state machine to clock the PDM mic and DMA the bitstream into a
// double buffer; a CIC-style decimating filter then produces 16 kHz int16
// samples that are pushed into the audio ring buffer drained by main().

#pragma once
#include <cstdint>
#include <cstddef>

namespace siren {

constexpr uint32_t kSampleRateHz = 16000;
constexpr size_t kAudioRingSamples = 32 * 1024;  // 2 s @ 16 kHz

void audio_init(uint clk_pin, uint data_pin);

// Pop up to `n` samples into `dst`. Returns number of samples actually read.
size_t audio_pop(int16_t *dst, size_t n);

// Number of samples currently buffered (cheap; no locking).
size_t audio_available();

}  // namespace siren
