#include "led_control.h"
#include "board_config.h"
#include "driver/gpio.h"
#include "esp_log.h"
#include "led_strip.h"

static const char *TAG = "LED";

static led_strip_handle_t s_strip;
static rgb_color_t s_rgb_state = RGB_OFF;
static rgb_color_t s_rgb_last_on = RGB_WHITE;
static const int s_single_gpio[LED_COUNT_INDIVIDUAL] = { LED1_GPIO, LED2_GPIO, LED3_GPIO };

esp_err_t led_control_init(int rgb_gpio)
{
    if (rgb_gpio >= 0) {
        led_strip_config_t cfg = {
            .strip_gpio_num = rgb_gpio,
            .max_leds = 1,
            .led_model = LED_MODEL_WS2812,
            .color_component_format = LED_STRIP_COLOR_COMPONENT_FMT_GRB,
        };
        led_strip_rmt_config_t rmt = {
            .clk_src = RMT_CLK_SRC_DEFAULT,
            .resolution_hz = 10 * 1000 * 1000,
        };
        esp_err_t err = led_strip_new_rmt_device(&cfg, &rmt, &s_strip);
        if (err != ESP_OK) {
            ESP_LOGE(TAG, "WS2812 on GPIO%d init failed: %s", rgb_gpio, esp_err_to_name(err));
            s_strip = NULL;
        } else {
            led_strip_clear(s_strip);
            ESP_LOGI(TAG, "RGB LED (WS2812) on GPIO%d ready", rgb_gpio);
        }
    } else {
        ESP_LOGW(TAG, "RGB LED not configured");
    }

    for (int i = 0; i < LED_COUNT_INDIVIDUAL; i++) {
        int g = s_single_gpio[i];
        if (g < 0) {
            ESP_LOGW(TAG, "LED %d not fitted (GPIO = -1)", i + 1);
            continue;
        }
        gpio_config_t io = {
            .pin_bit_mask = 1ULL << g,
            .mode = GPIO_MODE_OUTPUT,
        };
        ESP_ERROR_CHECK(gpio_config(&io));
        gpio_set_level(g, !LED_ACTIVE_LEVEL);
        ESP_LOGI(TAG, "LED %d on GPIO%d ready (active-%s)", i + 1, g,
                 LED_ACTIVE_LEVEL ? "high" : "low");
    }
    return ESP_OK;
}

bool led_rgb_available(void) { return s_strip != NULL; }
rgb_color_t led_rgb_get(void) { return s_rgb_state; }

esp_err_t led_rgb_set_raw(uint8_t r, uint8_t g, uint8_t b)
{
    if (!s_strip) return ESP_ERR_NOT_SUPPORTED;
    if (r == 0 && g == 0 && b == 0) return led_strip_clear(s_strip);
    esp_err_t err = led_strip_set_pixel(s_strip, 0, r, g, b);
    if (err == ESP_OK) err = led_strip_refresh(s_strip);
    return err;
}

esp_err_t led_rgb_set(rgb_color_t c)
{
    const uint8_t v = CONFIG_VA_RGB_BRIGHTNESS;
    esp_err_t err;
    switch (c) {
    case RGB_RED:   err = led_rgb_set_raw(v, 0, 0); break;
    case RGB_GREEN: err = led_rgb_set_raw(0, v, 0); break;
    case RGB_BLUE:  err = led_rgb_set_raw(0, 0, v); break;
    case RGB_WHITE: err = led_rgb_set_raw(v, v, v); break;
    default:        err = led_rgb_set_raw(0, 0, 0); c = RGB_OFF; break;
    }
    if (err == ESP_OK) {
        s_rgb_state = c;
        if (c != RGB_OFF) s_rgb_last_on = c;
    }
    return err;
}

esp_err_t led_rgb_on(void) { return led_rgb_set(s_rgb_last_on); }

bool led_single_available(int index)
{
    return index >= 1 && index <= LED_COUNT_INDIVIDUAL && s_single_gpio[index - 1] >= 0;
}

esp_err_t led_single_set(int index, bool on)
{
    if (!led_single_available(index)) return ESP_ERR_NOT_SUPPORTED;
    return gpio_set_level(s_single_gpio[index - 1], on ? LED_ACTIVE_LEVEL : !LED_ACTIVE_LEVEL);
}

void led_all_set(bool on)
{
    if (on) led_rgb_on(); else led_rgb_set(RGB_OFF);
    for (int i = 1; i <= LED_COUNT_INDIVIDUAL; i++) {
        led_single_set(i, on);
    }
}

const char *rgb_color_name(rgb_color_t c)
{
    static const char *n[] = { "OFF", "RED", "GREEN", "BLUE", "WHITE" };
    return (c >= RGB_OFF && c <= RGB_WHITE) ? n[c] : "?";
}
