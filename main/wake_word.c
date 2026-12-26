#include "wake_word.h"
#include <string.h>
#include "esp_log.h"
#include "esp_timer.h"
#include "tflm_runner.h"

static const char *TAG = "WAKE";

extern const uint8_t hello_esp_model_start[] asm("_binary_hello_esp_tflite_start");

static tflm_model_t *s_model;
static tflm_tensor_t s_in, s_out;
static bool s_transposed;   /* model input is [1, 96, 16] (onnx2tf layout) */

esp_err_t wake_word_init(void)
{
    ESP_LOGI("MODEL", "Loading custom Hello ESP model...");
    s_model = tflm_model_create("hello_esp", hello_esp_model_start, true);
    if (!s_model) return ESP_FAIL;
    tflm_model_input(s_model, 0, &s_in);
    tflm_model_output(s_model, 0, &s_out);

    if (s_in.type != TFLM_F32 || s_out.type != TFLM_F32 || s_in.ndims != 3) {
        ESP_LOGE(TAG, "hello_esp: expected float32 [1,a,b] input and float32 output");
        return ESP_ERR_INVALID_STATE;
    }
    if (s_in.dims[1] == EMB_DIM && s_in.dims[2] == EMB_WINDOW) {
        s_transposed = true;
    } else if (s_in.dims[1] == EMB_WINDOW && s_in.dims[2] == EMB_DIM) {
        s_transposed = false;
    } else {
        ESP_LOGE(TAG, "hello_esp: unsupported input shape [1,%d,%d]", s_in.dims[1], s_in.dims[2]);
        return ESP_ERR_INVALID_STATE;
    }
    ESP_LOGI("MODEL", "Model loaded successfully: input [1,%d,%d] (%s), output [1,1]",
             s_in.dims[1], s_in.dims[2], s_transposed ? "feature-major" : "time-major");
    return ESP_OK;
}

float wake_word_score(const float w[EMB_WINDOW][EMB_DIM], int32_t *us)
{
    const int64_t t0 = esp_timer_get_time();
    float *in = (float *)s_in.data;
    if (s_transposed) {
        for (int d = 0; d < EMB_DIM; d++)
            for (int t = 0; t < EMB_WINDOW; t++)
                in[d * EMB_WINDOW + t] = w[t][d];
    } else {
        memcpy(in, w, sizeof(float) * EMB_WINDOW * EMB_DIM);
    }
    if (tflm_model_invoke(s_model) != ESP_OK) return 0.0f;
    float score = ((const float *)s_out.data)[0];
    if (us) *us = (int32_t)(esp_timer_get_time() - t0);
    return score;
}
