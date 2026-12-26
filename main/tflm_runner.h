/* Thin C interface over TensorFlow Lite Micro (esp-tflite-micro, Apache-2.0). */
#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "esp_err.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct tflm_model tflm_model_t;

typedef enum { TFLM_F32 = 0, TFLM_INT8 = 1, TFLM_OTHER = 2 } tflm_type_t;

typedef struct {
    void       *data;
    tflm_type_t type;
    int         ndims;
    int         dims[6];
    size_t      bytes;
    float       scale;       /* int8 only */
    int         zero_point;  /* int8 only */
} tflm_tensor_t;

/* Loads a .tflite flatbuffer (must stay valid, e.g. in flash).
 * The tensor arena is sized automatically: a trial allocation in PSRAM
 * measures the exact need, then the real arena is placed in internal SRAM
 * (prefer_internal) or PSRAM. Returns NULL on failure. */
tflm_model_t *tflm_model_create(const char *name, const uint8_t *model_data, bool prefer_internal);

esp_err_t tflm_model_invoke(tflm_model_t *m);
esp_err_t tflm_model_input(tflm_model_t *m, int index, tflm_tensor_t *out);
esp_err_t tflm_model_output(tflm_model_t *m, int index, tflm_tensor_t *out);
size_t    tflm_model_arena_bytes(const tflm_model_t *m);
/* Run one inference and log time per operator type (diagnostics). */
void      tflm_model_profile(tflm_model_t *m);
void      tflm_model_destroy(tflm_model_t *m);
bool      tflm_model_arena_internal(const tflm_model_t *m);

#ifdef __cplusplus
}
#endif
