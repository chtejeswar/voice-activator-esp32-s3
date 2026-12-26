#pragma once
#include <stddef.h>
#include <stdint.h>
#include "esp_err.h"
#include "freertos/FreeRTOS.h"

#define MIC_SAMPLE_RATE      16000
#define MIC_CHUNK_SAMPLES    1280      /* 80 ms: openWakeWord's processing hop */

typedef struct {
    float    rms_dbfs;       /* RMS level of the chunk, dBFS (0 dBFS = int16 full scale) */
    float    peak_dbfs;
    float    dc_raw;         /* mean of the raw 24-bit samples before DC removal */
    uint32_t clipped;        /* samples clipped to int16 range after gain */
    uint32_t zero_raw;       /* raw samples exactly 0 (all-zero => wiring/L-R problem) */
} mic_chunk_stats_t;

/* Configure I2S0 standard (Philips) RX, 16 kHz, 32-bit slots, LEFT slot only
 * (INMP441 L/R pin tied to GND). */
esp_err_t mic_init(void);

/* MIC_TEST diagnostics: reads BOTH I2S slots for `seconds` and prints, per
 * slot, level, low-byte pattern, raw words and the bit-alignment check.
 * Call before mic_init(); releases the I2S channel when done. */
void mic_diagnose(int seconds);

/* Block until `n` samples are read. Output is float on the int16 scale
 * (+/-32768), DC-removed and multiplied by CONFIG_VA_MIC_GAIN - exactly what
 * openWakeWord's front-end expects. `stats` may be NULL. */
esp_err_t mic_read(float *out, size_t n, mic_chunk_stats_t *stats);
