#pragma once
#include <stdbool.h>
#include <stdint.h>
#include "esp_err.h"
#include "speech_embedding.h"

/* Class order MUST match tools/train_commands.py (LABELS). */
typedef enum {
    CMD_UNKNOWN = 0,
    CMD_TURN_ON_RED,
    CMD_TURN_ON_GREEN,
    CMD_TURN_ON_BLUE,
    CMD_TURN_ON_RGB,
    CMD_TURN_OFF_RGB,
    CMD_TURN_ON_LED1,
    CMD_TURN_OFF_LED1,
    CMD_TURN_ON_LED2,
    CMD_TURN_OFF_LED2,
    CMD_TURN_ON_LED3,
    CMD_TURN_OFF_LED3,
    CMD_TURN_ON_ALL,
    CMD_TURN_OFF_ALL,
    CMD_COUNT
} command_id_t;

/* Stage 2: open-source command classifier over the same 16 embeddings.
 * Returns ESP_ERR_NOT_FOUND if the firmware was built without
 * models/command_model.tflite. */
esp_err_t    command_init(void);
bool         command_available(void);

/* probs[CMD_COUNT] receives the softmax output. Returns the arg-max class. */
command_id_t command_classify(const float window[EMB_WINDOW][EMB_DIM], float probs[CMD_COUNT],
                              int32_t *inference_us);

const char  *command_text(command_id_t c);

/* Perform the LED action. Returns the time spent driving the LEDs (us). */
int32_t      command_execute(command_id_t c);
