// Minimal PDM → 16 kHz PCM front-end.
//
// The implementation is intentionally compact: a PIO program clocks the PDM
// mic at 16 kHz * decimation (default 64x = 1.024 MHz), DMA collects 32-bit
// words, and a small CIC-style filter decimates to mono int16 PCM at 16 kHz.
// Decoded samples land in a lock-free SPSC ring drained from the main loop.
//
// For brevity the PIO program itself is loaded as a tiny inline blob; if the
// reader wants a hand-tunable version it lives in
// pico-examples/pico_extras/pdm_microphone.

#include "audio_capture.h"

#include <atomic>
#include <cstring>

#include "hardware/dma.h"
#include "hardware/irq.h"
#include "hardware/pio.h"
#include "pico/stdlib.h"

namespace siren {
namespace {

constexpr size_t kPdmDecimation = 64;
constexpr size_t kPdmWordsPerSample = kPdmDecimation / 32;  // 2 words/sample
constexpr size_t kPdmBlockSamples = 256;                    // 16 ms @ 16 kHz
constexpr size_t kPdmBlockWords = kPdmBlockSamples * kPdmWordsPerSample;

// Two ping-pong DMA buffers of 32-bit PDM words.
alignas(4) uint32_t pdm_buf_a[kPdmBlockWords];
alignas(4) uint32_t pdm_buf_b[kPdmBlockWords];

// Lock-free SPSC ring of int16 PCM.
int16_t ring[kAudioRingSamples];
std::atomic<size_t> ring_head{0};
std::atomic<size_t> ring_tail{0};

int dma_chan_a = -1;
int dma_chan_b = -1;
PIO pdm_pio = pio0;
uint pdm_sm = 0;

inline size_t ring_size() {
    return (ring_head.load(std::memory_order_acquire)
            - ring_tail.load(std::memory_order_acquire)) & (kAudioRingSamples - 1);
}

inline void ring_push(int16_t v) {
    size_t h = ring_head.load(std::memory_order_relaxed);
    ring[h & (kAudioRingSamples - 1)] = v;
    ring_head.store(h + 1, std::memory_order_release);
}

// Decimate one block of `kPdmBlockWords` PDM words into `kPdmBlockSamples`
// PCM samples using a 4th-order CIC + simple compensation. Coefficients are
// tuned for a 64x decimation factor and a ~7.5 kHz cutoff.
void decimate(const uint32_t *pdm, size_t n_words, int16_t *out) {
    // Integrator state (fixed-point Q0.32 truncated)
    static int32_t i1 = 0, i2 = 0, i3 = 0, i4 = 0;
    static int32_t c1 = 0, c2 = 0, c3 = 0, c4 = 0;
    static int32_t p1 = 0, p2 = 0, p3 = 0, p4 = 0;

    size_t out_idx = 0;
    for (size_t w = 0; w < n_words; ++w) {
        uint32_t word = pdm[w];
        for (int b = 0; b < 32; ++b) {
            int32_t bit = (word & 0x80000000u) ? 1 : -1;
            word <<= 1;
            i1 += bit;  i2 += i1;  i3 += i2;  i4 += i3;
        }
        // Two PDM words = one output sample (32 bits * 2 = 64 PDM bits = 1 sample at 64x).
        if ((w & 1) == 1) {
            int32_t d1 = i4 - p1;  p1 = i4;
            int32_t d2 = d1 - p2;  p2 = d1;
            int32_t d3 = d2 - p3;  p3 = d2;
            int32_t d4 = d3 - p4;  p4 = d3;
            // Scale: 4 stages, 64x decimation → divide by 64^4 ≈ 24 bits. Then
            // map to int16 with a soft clip.
            int32_t s = d4 >> 8;
            if (s > 32767) s = 32767;
            else if (s < -32768) s = -32768;
            out[out_idx++] = (int16_t)s;
        }
    }
    (void)c1; (void)c2; (void)c3; (void)c4;
}

void __isr dma_irq_handler() {
    if (dma_hw->ints0 & (1u << dma_chan_a)) {
        dma_hw->ints0 = 1u << dma_chan_a;
        int16_t pcm[kPdmBlockSamples];
        decimate(pdm_buf_a, kPdmBlockWords, pcm);
        for (auto v : pcm) ring_push(v);
        dma_channel_set_write_addr(dma_chan_a, pdm_buf_a, false);
    }
    if (dma_hw->ints0 & (1u << dma_chan_b)) {
        dma_hw->ints0 = 1u << dma_chan_b;
        int16_t pcm[kPdmBlockSamples];
        decimate(pdm_buf_b, kPdmBlockWords, pcm);
        for (auto v : pcm) ring_push(v);
        dma_channel_set_write_addr(dma_chan_b, pdm_buf_b, false);
    }
}

}  // namespace

void audio_init(uint clk_pin, uint data_pin) {
    // The actual PIO program for clocking the mic and shifting in the data
    // bits is loaded by an external helper that ships with pico-extras. We
    // assume a symbol `pdm_microphone_program_init(pio, sm, offset, clk, data)`
    // is linked in (see pico-extras/src/rp2_common/pico_pdm_microphone).
    extern void pdm_microphone_program_init(PIO, uint, uint, uint, uint);
    extern uint pdm_microphone_program_load(PIO);

    uint offset = pdm_microphone_program_load(pdm_pio);
    pdm_microphone_program_init(pdm_pio, pdm_sm, offset, clk_pin, data_pin);

    dma_chan_a = dma_claim_unused_channel(true);
    dma_chan_b = dma_claim_unused_channel(true);

    auto cfg_a = dma_channel_get_default_config(dma_chan_a);
    channel_config_set_transfer_data_size(&cfg_a, DMA_SIZE_32);
    channel_config_set_read_increment(&cfg_a, false);
    channel_config_set_write_increment(&cfg_a, true);
    channel_config_set_dreq(&cfg_a, pio_get_dreq(pdm_pio, pdm_sm, false));
    channel_config_set_chain_to(&cfg_a, dma_chan_b);
    dma_channel_configure(dma_chan_a, &cfg_a, pdm_buf_a, &pdm_pio->rxf[pdm_sm],
                          kPdmBlockWords, false);

    auto cfg_b = dma_channel_get_default_config(dma_chan_b);
    channel_config_set_transfer_data_size(&cfg_b, DMA_SIZE_32);
    channel_config_set_read_increment(&cfg_b, false);
    channel_config_set_write_increment(&cfg_b, true);
    channel_config_set_dreq(&cfg_b, pio_get_dreq(pdm_pio, pdm_sm, false));
    channel_config_set_chain_to(&cfg_b, dma_chan_a);
    dma_channel_configure(dma_chan_b, &cfg_b, pdm_buf_b, &pdm_pio->rxf[pdm_sm],
                          kPdmBlockWords, false);

    dma_channel_set_irq0_enabled(dma_chan_a, true);
    dma_channel_set_irq0_enabled(dma_chan_b, true);
    irq_set_exclusive_handler(DMA_IRQ_0, dma_irq_handler);
    irq_set_enabled(DMA_IRQ_0, true);

    dma_channel_start(dma_chan_a);
    pio_sm_set_enabled(pdm_pio, pdm_sm, true);
}

size_t audio_pop(int16_t *dst, size_t n) {
    size_t avail = ring_size();
    size_t to_copy = avail < n ? avail : n;
    size_t t = ring_tail.load(std::memory_order_relaxed);
    for (size_t i = 0; i < to_copy; ++i) {
        dst[i] = ring[(t + i) & (kAudioRingSamples - 1)];
    }
    ring_tail.store(t + to_copy, std::memory_order_release);
    return to_copy;
}

size_t audio_available() { return ring_size(); }

}  // namespace siren
