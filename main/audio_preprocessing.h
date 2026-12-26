#pragma once
#include <stdbool.h>
#include "esp_err.h"
#include "microphone.h"

/* openWakeWord front-end (re-implementation of melspectrogram.tflite):
 *   frame 512 / hop 160 / periodic Hann(400) centred in the 512 frame,
 *   |FFT|^2 -> 32 mel bands (matrix exported from the model) ->
 *   10*log10(max(x,1e-10)) -> max(x, chunk_max - 80) -> x/10 + 2           */
#define MEL_BINS              32
#define MEL_FRAMES_PER_CHUNK  8          /* 1280 samples / 160 hop           */
#define MEL_CONTEXT_SAMPLES   480        /* samples kept from previous chunk */

esp_err_t audio_pre_init(void);

/* Feed exactly MIC_CHUNK_SAMPLES new samples, receive 8 x 32 log-mel frames. */
void audio_pre_process_chunk(const float *new_samples,
                             float out[MEL_FRAMES_PER_CHUNK][MEL_BINS]);

/* ---- Energy voice-activity detector (gates the neural network) ---- */
typedef struct {
    float noise_floor_dbfs;
    bool  speech;          /* this chunk is above floor + margin */
} vad_state_t;

void vad_init(vad_state_t *v);
bool vad_update(vad_state_t *v, float chunk_rms_dbfs);
