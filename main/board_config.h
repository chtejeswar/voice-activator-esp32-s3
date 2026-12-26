/*
 * board_config.h - single place for every pin assignment.
 * Values come from menuconfig ("Voice Activator (SIH26172)" -> "Board pins").
 *
 * Board: ESP32-S3-N16R8 dual-USB-C clone ("678AB V0.0.1", YD-ESP32-S3 style).
 *
 * Wiring:
 *   INMP441 VDD -> 3V3      INMP441 GND -> GND     INMP441 L/R -> GND (left slot)
 *   INMP441 SD  -> GPIO4    INMP441 SCK -> GPIO5   INMP441 WS  -> GPIO6
 *   LED1: GPIO15 -> 330R -> LED anode(+), LED cathode(-) -> GND
 *   LED2: GPIO16 -> 330R -> LED anode(+), LED cathode(-) -> GND
 *   LED3: GPIO17 -> 330R -> LED anode(+), LED cathode(-) -> GND
 *   RGB : onboard WS2812, GPIO48 (to be confirmed with LED_TEST mode)
 *
 * Pins to avoid on N16R8: 0/3/45/46 (strapping), 19/20 (USB), 43/44 (UART0
 * console), 26-37 (flash + octal PSRAM).
 */
#pragma once
#include "sdkconfig.h"

#define MIC_I2S_SD_GPIO     CONFIG_VA_MIC_SD_GPIO
#define MIC_I2S_SCK_GPIO    CONFIG_VA_MIC_SCK_GPIO
#define MIC_I2S_WS_GPIO     CONFIG_VA_MIC_WS_GPIO

#define RGB_LED_GPIO        CONFIG_VA_RGB_LED_GPIO
#define RGB_LED_GPIO_CANDIDATE_A   48   /* DevKitC-1 v1.0 / YD-style clones */
#define RGB_LED_GPIO_CANDIDATE_B   38   /* DevKitC-1 v1.1 */

#define LED1_GPIO           CONFIG_VA_LED1_GPIO
#define LED2_GPIO           CONFIG_VA_LED2_GPIO
#define LED3_GPIO           CONFIG_VA_LED3_GPIO
#ifdef CONFIG_VA_LED_ACTIVE_HIGH
#define LED_ACTIVE_LEVEL    1
#else
#define LED_ACTIVE_LEVEL    0
#endif
