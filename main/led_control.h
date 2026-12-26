#pragma once
#include <stdbool.h>
#include <stdint.h>
#include "esp_err.h"

#define LED_COUNT_INDIVIDUAL 3

typedef enum {
    RGB_OFF = 0,
    RGB_RED,
    RGB_GREEN,
    RGB_BLUE,
    RGB_WHITE,
} rgb_color_t;

/* Initialise the WS2812 on rgb_gpio (-1 = none) and every individual LED
 * whose GPIO (menuconfig) is >= 0. */
esp_err_t   led_control_init(int rgb_gpio);

/* RGB LED. Returns after the ~30 us RMT frame has been sent. */
esp_err_t   led_rgb_set(rgb_color_t color);
esp_err_t   led_rgb_on(void);              /* last non-off colour, white by default */
esp_err_t   led_rgb_set_raw(uint8_t r, uint8_t g, uint8_t b);
bool        led_rgb_available(void);
rgb_color_t led_rgb_get(void);

/* Individual LEDs, index 1..3. ESP_ERR_NOT_SUPPORTED if not fitted. */
esp_err_t   led_single_set(int index, bool on);
bool        led_single_available(int index);

/* RGB (white / last colour) + all fitted individual LEDs. */
void        led_all_set(bool on);

const char *rgb_color_name(rgb_color_t c);
