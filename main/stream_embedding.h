/*
 * Streaming (incremental) execution of openWakeWord's embedding network.
 *
 * The network only convolves along time with VALID 3x1 kernels and pools
 * time by 2 three times, so moving the 76-frame window by one chunk
 * (8 frames) shifts every layer by a whole number of rows (8/4/2/1). Each new
 * chunk therefore only needs the NEW rows of every layer plus 2 rows of
 * context per time-convolution: ~5.5 M MAC instead of 42 M.
 *
 * All layer parameters (per-channel multipliers, zero points, LUTs) are taken
 * from TFLM's own Prepare() of embedding_model_int8.tflite, the convolutions
 * run on the same ESP-NN routine TFLM uses, and a boot-time self-test checks
 * the result against a full TFLM inference.
 */
#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "esp_err.h"
#include "tflm_runner.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Load the TFLM reference model (arena in PSRAM, used for the self-test and
 * as fallback) and build the streaming engine from its prepared operators.
 * *ref is set whenever the TFLM model loaded. Returns ESP_ERR_NOT_SUPPORTED if
 * the graph cannot be streamed (TFLM must then be used). */
esp_err_t semb_create(const uint8_t *model_data, tflm_model_t **ref);

/* Compute one window from scratch: rows = the last semb_prime_rows() (82)
 * input rows [n][32] int8 (model input quantisation), processed as 10
 * streaming steps. Leaves the engine primed for semb_step(). */
esp_err_t semb_prime(const int8_t *rows, int n_rows, int8_t out[96]);
int       semb_prime_rows(void);

/* Next window = previous window shifted by n_new rows (8 = one chunk).
 * Pass the last n_new + semb_input_context_rows() input rows. */
esp_err_t semb_step(const int8_t *rows, int n_rows, int8_t out[96]);
int       semb_input_context_rows(void);

bool      semb_primed(void);
void      semb_invalidate(void);
size_t    semb_ram_bytes(void);     /* internal SRAM used by the engine */

#ifdef __cplusplus
}
#endif
