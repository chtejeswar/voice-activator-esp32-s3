#pragma once
#include <stdint.h>
#include "esp_err.h"
#include "speech_embedding.h"

/* Stage 1: the user's own openWakeWord "Hello ESP" classifier (hello_esp.tflite,
 * unchanged). Input: last 16 embeddings. Output: probability 0..1. */
esp_err_t wake_word_init(void);
float     wake_word_score(const float window[EMB_WINDOW][EMB_DIM], int32_t *inference_us);
