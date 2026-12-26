#include "command_recognition.h"
#include <string.h>
#include "esp_log.h"
#include "esp_timer.h"
#include "led_control.h"
#include "tflm_runner.h"

static const char *TAG = "COMMAND";

static const char *const s_text[CMD_COUNT] = {
    [CMD_UNKNOWN]       = "(unknown)",
    [CMD_TURN_ON_RED]   = "Turn on red",
    [CMD_TURN_ON_GREEN] = "Turn on green",
    [CMD_TURN_ON_BLUE]  = "Turn on blue",
    [CMD_TURN_ON_RGB]   = "Turn on RGB",
    [CMD_TURN_OFF_RGB]  = "Turn off RGB",
    [CMD_TURN_ON_LED1]  = "Turn on LED 1",
    [CMD_TURN_OFF_LED1] = "Turn off LED 1",
    [CMD_TURN_ON_LED2]  = "Turn on LED 2",
    [CMD_TURN_OFF_LED2] = "Turn off LED 2",
    [CMD_TURN_ON_LED3]  = "Turn on LED 3",
    [CMD_TURN_OFF_LED3] = "Turn off LED 3",
    [CMD_TURN_ON_ALL]   = "Turn on all LEDs",
    [CMD_TURN_OFF_ALL]  = "Turn off all LEDs",
};

#ifdef HAVE_COMMAND_MODEL
extern const uint8_t command_model_start[] asm("_binary_command_model_tflite_start");
#endif

static tflm_model_t *s_model;
static tflm_tensor_t s_in, s_out;
static bool s_transposed;

esp_err_t command_init(void)
{
#ifndef HAVE_COMMAND_MODEL
    ESP_LOGW(TAG, "Built without models/command_model.tflite - stage 2 disabled. "
                  "Train it with tools/train_commands.py and rebuild.");
    return ESP_ERR_NOT_FOUND;
#else
    s_model = tflm_model_create("command_model", command_model_start, true);
    if (!s_model) return ESP_FAIL;
    tflm_model_input(s_model, 0, &s_in);
    tflm_model_output(s_model, 0, &s_out);
    int n_out = 1;
    for (int i = 0; i < s_out.ndims; i++) n_out *= s_out.dims[i];
    if (s_in.type != TFLM_F32 || s_out.type != TFLM_F32 || s_in.ndims != 3 || n_out != CMD_COUNT) {
        ESP_LOGE(TAG, "command model must be float32 [1,16,96] -> [1,%d] (got %d outputs)", CMD_COUNT, n_out);
        s_model = NULL;
        return ESP_ERR_INVALID_STATE;
    }
    s_transposed = (s_in.dims[1] == EMB_DIM && s_in.dims[2] == EMB_WINDOW);
    if (!s_transposed && !(s_in.dims[1] == EMB_WINDOW && s_in.dims[2] == EMB_DIM)) {
        ESP_LOGE(TAG, "command model: unsupported input [1,%d,%d]", s_in.dims[1], s_in.dims[2]);
        s_model = NULL;
        return ESP_ERR_INVALID_STATE;
    }
    ESP_LOGI(TAG, "Command model loaded: %d classes", CMD_COUNT);
    return ESP_OK;
#endif
}

bool command_available(void) { return s_model != NULL; }

command_id_t command_classify(const float w[EMB_WINDOW][EMB_DIM], float probs[CMD_COUNT], int32_t *us)
{
    memset(probs, 0, sizeof(float) * CMD_COUNT);
    if (!s_model) return CMD_UNKNOWN;
    const int64_t t0 = esp_timer_get_time();
    float *in = (float *)s_in.data;
    if (s_transposed) {
        for (int d = 0; d < EMB_DIM; d++)
            for (int t = 0; t < EMB_WINDOW; t++)
                in[d * EMB_WINDOW + t] = w[t][d];
    } else {
        memcpy(in, w, sizeof(float) * EMB_WINDOW * EMB_DIM);
    }
    if (tflm_model_invoke(s_model) != ESP_OK) return CMD_UNKNOWN;
    memcpy(probs, s_out.data, sizeof(float) * CMD_COUNT);
    if (us) *us = (int32_t)(esp_timer_get_time() - t0);

    int best = 0;
    for (int i = 1; i < CMD_COUNT; i++) {
        if (probs[i] > probs[best]) best = i;
    }
    return (command_id_t)best;
}

const char *command_text(command_id_t c)
{
    return (c >= 0 && c < CMD_COUNT) ? s_text[c] : "?";
}

static void single(int idx, bool on)
{
    if (led_single_set(idx, on) == ESP_OK) {
        ESP_LOGI("LED", "LED %d turned %s", idx, on ? "ON" : "OFF");
    } else {
        ESP_LOGW("LED", "LED %d is not fitted on this board", idx);
    }
}

static void rgb(rgb_color_t c)
{
    if (led_rgb_set(c) == ESP_OK) {
        ESP_LOGI("LED", "RGB LED changed to %s", rgb_color_name(c));
    } else {
        ESP_LOGW("LED", "RGB LED not available");
    }
}

int32_t command_execute(command_id_t c)
{
    const int64_t t0 = esp_timer_get_time();
    switch (c) {
    case CMD_TURN_ON_RED:   rgb(RGB_RED); break;
    case CMD_TURN_ON_GREEN: rgb(RGB_GREEN); break;
    case CMD_TURN_ON_BLUE:  rgb(RGB_BLUE); break;
    case CMD_TURN_ON_RGB:
        if (led_rgb_on() == ESP_OK) ESP_LOGI("LED", "RGB LED turned ON (%s)", rgb_color_name(led_rgb_get()));
        break;
    case CMD_TURN_OFF_RGB:  rgb(RGB_OFF); break;
    case CMD_TURN_ON_LED1:  single(1, true); break;
    case CMD_TURN_OFF_LED1: single(1, false); break;
    case CMD_TURN_ON_LED2:  single(2, true); break;
    case CMD_TURN_OFF_LED2: single(2, false); break;
    case CMD_TURN_ON_LED3:  single(3, true); break;
    case CMD_TURN_OFF_LED3: single(3, false); break;
    case CMD_TURN_ON_ALL:
        led_all_set(true);
        ESP_LOGI("LED", "All LEDs turned ON");
        break;
    case CMD_TURN_OFF_ALL:
        led_all_set(false);
        ESP_LOGI("LED", "All LEDs turned OFF");
        break;
    default:
        break;
    }
    return (int32_t)(esp_timer_get_time() - t0);
}
