/*
 * LOW LATENCY AND EFFICIENT VOICE ACTIVATOR FOR EDGE DEVICES  (SIH26172)
 *
 *  audio task (core 0)                 inference task (core 1)
 *  â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€                 â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
 *  INMP441 â”€I2Sâ”€â–º 80 ms chunk          energy VAD â”€â–º gate the embedding NN
 *  DC block + gain                     embedding_model_int8 (96-d / 80 ms)
 *  512-FFT log-mel (8x32)  â”€â”€queueâ”€â”€â–º  Stage 1: hello_esp.tflite  â”€â–º WAKE
 *                                      Stage 2: command_model.tflite â”€â–º LED
 *
 * Modes (menuconfig â†’ Voice Activator â†’ Firmware mode): NORMAL, MIC_TEST, LED_TEST.
 */
#include <math.h>
#include <stdio.h>
#include <string.h>
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/task.h"
#include "esp_chip_info.h"
#include "esp_flash.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_psram.h"
#include "esp_timer.h"
#include "led_strip.h"

#include "audio_preprocessing.h"
#include "board_config.h"
#include "command_recognition.h"
#include "led_control.h"
#include "microphone.h"
#include "speech_embedding.h"
#include "system_monitor.h"
#include "wake_word.h"

#define CHUNK_MS 80
#define MS_TO_CHUNKS(ms) (((ms) + CHUNK_MS - 1) / CHUNK_MS)

/* ------------------------------------------------------------------ boot */
static void print_board_info(void)
{
    esp_chip_info_t chip;
    esp_chip_info(&chip);
    uint32_t flash = 0;
    esp_flash_get_size(NULL, &flash);
    ESP_LOGI("BOOT", "ESP32-S3 initialized (rev v%d.%d, %d cores, %d MHz, flash %u MB, PSRAM %u KB)",
             chip.revision / 100, chip.revision % 100, chip.cores, CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ,
             (unsigned)(flash >> 20),
             esp_psram_is_initialized() ? (unsigned)(esp_psram_get_size() / 1024) : 0);
}

/* =================================================================== NORMAL */
#ifdef CONFIG_VA_MODE_NORMAL

typedef struct {
    float   mel[MEL_FRAMES_PER_CHUNK][MEL_BINS];
    float   rms_dbfs;
    int64_t t_end_us;        /* time the last sample of this chunk was received */
} chunk_msg_t;

#define QUEUE_DEPTH 12       /* ~1 s of slack if inference falls behind */

static QueueHandle_t s_queue;
static volatile uint32_t s_dropped;

static void audio_task(void *arg)
{
    static float samples[MIC_CHUNK_SAMPLES];
    static chunk_msg_t msg;
    mic_chunk_stats_t st;
    for (;;) {
        if (mic_read(samples, MIC_CHUNK_SAMPLES, &st) != ESP_OK) {
            ESP_LOGE("MIC", "I2S read failed");
            vTaskDelay(pdMS_TO_TICKS(10));
            continue;
        }
        msg.t_end_us = esp_timer_get_time();
        msg.rms_dbfs = st.rms_dbfs;
        audio_pre_process_chunk(samples, msg.mel);
        if (xQueueSend(s_queue, &msg, 0) != pdTRUE) s_dropped++;
    }
}

typedef enum { ST_WAIT_WAKE, ST_LISTEN_CMD } state_t;

#define T_RING 64
static int64_t s_t_end[T_RING];           /* capture time of recent chunks */

static void enter_wait_wake(state_t *st)
{
    *st = ST_WAIT_WAKE;
    ESP_LOGI("STATE", "Waiting for wake word...");
}

static void record_embedding(int32_t us)
{
    sysmon_add_embedding_us(us, emb_last_was_prime());   /* read the flag after emb_compute() */
}

static void inference_task(void *arg)
{
    static chunk_msg_t msg;
    static float window[EMB_WINDOW][EMB_DIM];
    static float probs[3][CMD_COUNT];       /* last 3 command evaluations */

    const float wake_thr = CONFIG_VA_WAKE_THRESHOLD_PCT / 100.0f;
    const float cmd_thr = CONFIG_VA_CMD_THRESHOLD_PCT / 100.0f;
    const int hang = MS_TO_CHUNKS(CONFIG_VA_VAD_HANGOVER_MS);
    const int end_sil = MS_TO_CHUNKS(CONFIG_VA_CMD_END_SILENCE_MS);
    const int refractory = MS_TO_CHUNKS(CONFIG_VA_WAKE_REFRACTORY_MS);
    const int timeout = MS_TO_CHUNKS(CONFIG_VA_CMD_TIMEOUT_MS);
    const int max_cmd_len = MS_TO_CHUNKS(2000);
    const uint32_t warmup = 9 + EMB_WINDOW;    /* first full real window */
#ifdef CONFIG_VA_VAD_GATING
    const bool gating = true;
#else
    const bool gating = false;
#endif

    vad_state_t vad;
    vad_init(&vad);
    state_t state;
    enter_wait_wake(&state);

    int64_t last_speech = -1000, last_computed = -1, last_wake = -1000;
    bool was_active = false;
    int bg_counter = 0;
    float seg_max_score = 0;

    /* command-stage variables */
    uint32_t cmd_first_valid = 0, cmd_deadline = 0;
    bool cmd_started = false, cmd_armed = false;
    int cmd_silence = 0, n_probs = 0;
    int64_t cmd_first_speech = 0, cmd_last_voiced = 0;

    for (;;) {
        xQueueReceive(s_queue, &msg, portMAX_DELAY);
        const uint32_t n = emb_push_mel_chunk(msg.mel);
        s_t_end[n % T_RING] = msg.t_end_us;

        const bool speech = vad_update(&vad, msg.rms_dbfs);
        if (speech) last_speech = n;

        const bool active = !gating || state == ST_LISTEN_CMD || ((int64_t)n - last_speech) <= hang;
        bool computed = false;

        if (active) {
            if (!was_active && gating) {
                /* speech onset: recompute a short pre-roll so the classifier
                 * sees the start of the word exactly as without gating */
                int64_t from = (int64_t)n - CONFIG_VA_VAD_PREROLL_CHUNKS;
                if (from <= last_computed) from = last_computed + 1;
                for (int64_t c = from; c < n; c++) {
                    if (emb_can_compute(c)) record_embedding(emb_compute(c));
                }
                seg_max_score = 0;
            }
            if (emb_can_compute(n)) {
                record_embedding(emb_compute(n));
                last_computed = n;
                computed = true;
            }
            bg_counter = 0;
        } else {
            if (was_active && state == ST_WAIT_WAKE && seg_max_score > 0.05f) {
                ESP_LOGI("WAKE", "speech segment ended, max Hello ESP score %.2f", seg_max_score);
            }
            if (CONFIG_VA_BG_REFRESH_CHUNKS > 0 && ++bg_counter >= CONFIG_VA_BG_REFRESH_CHUNKS &&
                emb_can_compute(n)) {
                record_embedding(emb_compute(n));
                emb_set_background_from(n);
                last_computed = n;
                bg_counter = 0;
            }
        }
        if (computed && !emb_has_background()) emb_set_background_from(n);
        was_active = active;
        sysmon_count_chunk(active, speech, msg.rms_dbfs, vad.noise_floor_dbfs);

        if (!computed) continue;

        /* ---------------------------------------------------- stage 1 */
        if (state == ST_WAIT_WAKE) {
            int32_t us = 0;
            emb_build_window(n, 0, window);
            float score = wake_word_score(window, &us);
            sysmon_add_classifier_us(us);
            if (score > seg_max_score) seg_max_score = score;

            if (score >= wake_thr && n >= warmup && ((int64_t)n - last_wake) >= refractory) {
                const int64_t now = esp_timer_get_time();
                last_wake = n;
                ESP_LOGI("WAKE", "Hello ESP detected! (score %.2f)", score);
                ESP_LOGI("LATENCY", "wake: %.1f ms from end of audio chunk to detection "
                                    "(embedding+classifier, queue %u)",
                         (now - msg.t_end_us) / 1000.0, (unsigned)uxQueueMessagesWaiting(s_queue));
                if (!command_available()) {
                    ESP_LOGW("COMMAND", "No command model in this build - returning to wake-word mode");
                    enter_wait_wake(&state);
                    continue;
                }
                state = ST_LISTEN_CMD;
                cmd_first_valid = n + 1;
                cmd_deadline = n + timeout;
                cmd_started = false;
                cmd_armed = false;      /* armed by the first silent chunk after "Hello ESP" */
                cmd_silence = 0;
                n_probs = 0;
                ESP_LOGI("STATE", "Listening for voice command...");
            }
            continue;
        }

        /* ---------------------------------------------------- stage 2 */
        int32_t us = 0;
        emb_build_window(n, cmd_first_valid, window);
        command_classify(window, probs[n_probs % 3], &us);
        n_probs++;
        sysmon_add_classifier_us(us);

        if (n >= cmd_first_valid && !speech) cmd_armed = true;
        if (n >= cmd_first_valid && cmd_armed) {
            if (speech) {
                if (!cmd_started) {
                    cmd_first_speech = n;
                    ESP_LOGI("COMMAND", "command speech started %d ms after wake detection",
                             (int)(n - (cmd_first_valid - 1)) * CHUNK_MS);
                }
                cmd_started = true;
                cmd_silence = 0;
                cmd_last_voiced = n;
            } else if (cmd_started) {
                cmd_silence++;
            }
        }

        const bool ended = cmd_started && (cmd_silence >= end_sil ||
                                           ((int64_t)n - cmd_first_speech) >= max_cmd_len);
        if (ended) {
            /* best class over the last 3 windows, ignoring "unknown" */
            int best = CMD_UNKNOWN;
            float best_p = 0;
            const int k = n_probs < 3 ? n_probs : 3;
            for (int j = 0; j < k; j++) {
                for (int c = 1; c < CMD_COUNT; c++) {
                    if (probs[j][c] > best_p) { best_p = probs[j][c]; best = c; }
                }
            }
            const int64_t t_decide = esp_timer_get_time();
            const int64_t t_speech_end = s_t_end[cmd_last_voiced % T_RING];
            {
                /* diagnostics: top 3 classes (incl. unknown) of the latest window */
                const float *p = probs[(n_probs - 1) % 3];
                int top[3] = { 0, 0, 0 };
                for (int t = 0; t < 3; t++) {
                    int bi = -1;
                    for (int c = 0; c < CMD_COUNT; c++) {
                        bool used = false;
                        for (int u = 0; u < t; u++) used |= top[u] == c;
                        if (!used && (bi < 0 || p[c] > p[bi])) bi = c;
                    }
                    top[t] = bi;
                }
                ESP_LOGI("COMMAND", "speech %d ms | top: %s %.3f, %s %.3f, %s %.3f",
                         (int)(cmd_last_voiced - cmd_first_speech + 1) * CHUNK_MS,
                         command_text(top[0]), p[top[0]], command_text(top[1]), p[top[1]],
                         command_text(top[2]), p[top[2]]);
            }
            if (best != CMD_UNKNOWN && best_p >= cmd_thr) {
                ESP_LOGI("COMMAND", "%s (confidence %.2f)", command_text(best), best_p);
                int32_t led_us = command_execute((command_id_t)best);
                const int64_t t_led = esp_timer_get_time();
                ESP_LOGI("LATENCY", "command: %.1f ms after end of speech (incl. %d ms end-of-speech "
                                    "silence) | classifier %.2f ms | LED %.3f ms | total speech-end->LED %.1f ms",
                         (t_decide - t_speech_end) / 1000.0, end_sil * CHUNK_MS, us / 1000.0,
                         led_us / 1000.0, (t_led - t_speech_end) / 1000.0);
            } else {
                ESP_LOGW("COMMAND", "Not recognized (best guess \"%s\" %.2f < %.2f)",
                         command_text(best), best_p, cmd_thr);
            }
            enter_wait_wake(&state);
        } else if (n >= cmd_deadline) {
            ESP_LOGW("COMMAND", "Timeout: no command within %d ms", CONFIG_VA_CMD_TIMEOUT_MS);
            enter_wait_wake(&state);
        }

        if (s_dropped) {
            ESP_LOGW("MIC", "%u audio chunks dropped (inference too slow)", (unsigned)s_dropped);
            s_dropped = 0;
        }
    }
}

static void run_normal(void)
{
    ESP_ERROR_CHECK(emb_init());      /* first: largest internal-SRAM block for its arena */
    led_control_init(RGB_LED_GPIO);
    ESP_ERROR_CHECK(mic_init());
    ESP_ERROR_CHECK(audio_pre_init());
    ESP_ERROR_CHECK(wake_word_init());
    command_init();   /* optional: stage 2 disabled if the model is missing */

    ESP_LOGI("BOOT", "Sample rate %d Hz | chunk %d samples (%d ms) | wake thr %.2f | cmd thr %.2f | "
                     "VAD gating %s",
             MIC_SAMPLE_RATE, MIC_CHUNK_SAMPLES, CHUNK_MS, CONFIG_VA_WAKE_THRESHOLD_PCT / 100.0,
             CONFIG_VA_CMD_THRESHOLD_PCT / 100.0,
#ifdef CONFIG_VA_VAD_GATING
             "ON"
#else
             "OFF"
#endif
    );

    s_queue = xQueueCreate(QUEUE_DEPTH, sizeof(chunk_msg_t));
    configASSERT(s_queue);
    sysmon_report_memory("after init");

    xTaskCreatePinnedToCore(inference_task, "inference", 8192, NULL, 9, NULL, 1);
    xTaskCreatePinnedToCore(audio_task, "audio", 4096, NULL, 10, NULL, 0);
    sysmon_start();
}
#endif /* CONFIG_VA_MODE_NORMAL */

/* ================================================================= MIC_TEST */
#ifdef CONFIG_VA_MODE_MIC_TEST
static void run_mic_test(void)
{
    mic_diagnose(4);                 /* raw both-slot + bit-alignment check */
    ESP_ERROR_CHECK(mic_init());
    ESP_LOGI("MIC", "MIC TEST: speak at ~30-50 cm. Target speech level about -35..-20 dBFS; "
                    "silence should be well below -60 dBFS. Change gain in menuconfig.");
    static float buf[8000];
    mic_chunk_stats_t st;
    vad_state_t vad;
    vad_init(&vad);
    for (;;) {
        mic_read(buf, 8000, &st);   /* 500 ms */
        vad_update(&vad, st.rms_dbfs);
        int bars = (int)((st.rms_dbfs + 90.0f) / 2.0f);
        if (bars < 0) bars = 0;
        if (bars > 45) bars = 45;
        char meter[46];
        memset(meter, '#', bars);
        meter[bars] = 0;
        ESP_LOGI("MIC", "rms %6.1f dBFS  peak %6.1f dBFS  floor %6.1f  DC %8.0f  zero %4u  clip %3u  %s|%s",
                 st.rms_dbfs, st.peak_dbfs, vad.noise_floor_dbfs, st.dc_raw, (unsigned)st.zero_raw,
                 (unsigned)st.clipped, vad.speech ? "SPEECH" : "      ", meter);
        if (st.zero_raw == 8000) {
            ESP_LOGW("MIC", "All samples are zero: check SD wire (GPIO4), VDD=3V3, and that L/R is tied to GND");
        }
    }
}
#endif

/* ================================================================= LED_TEST */
#ifdef CONFIG_VA_MODE_LED_TEST
static void probe_ws2812(int gpio)
{
    led_strip_config_t cfg = {
        .strip_gpio_num = gpio, .max_leds = 1, .led_model = LED_MODEL_WS2812,
        .color_component_format = LED_STRIP_COLOR_COMPONENT_FMT_GRB,
    };
    led_strip_rmt_config_t rmt = { .clk_src = RMT_CLK_SRC_DEFAULT, .resolution_hz = 10 * 1000 * 1000 };
    led_strip_handle_t h;
    if (led_strip_new_rmt_device(&cfg, &rmt, &h) != ESP_OK) return;
    static const struct { const char *name; uint8_t r, g, b; } seq[] = {
        { "RED", 40, 0, 0 }, { "GREEN", 0, 40, 0 }, { "BLUE", 0, 0, 40 },
    };
    for (int i = 0; i < 3; i++) {
        ESP_LOGI("PROBE", ">>> GPIO%d -> %s  (does the onboard RGB LED show %s?)", gpio, seq[i].name, seq[i].name);
        led_strip_set_pixel(h, 0, seq[i].r, seq[i].g, seq[i].b);
        led_strip_refresh(h);
        vTaskDelay(pdMS_TO_TICKS(2000));
    }
    led_strip_clear(h);
    led_strip_del(h);
    vTaskDelay(pdMS_TO_TICKS(1000));
}

static void run_led_test(void)
{
    for (int k = 0; k < 2; k++) {
        ESP_LOGI("PROBE", "===== RGB pin probe %d/2 (configured RGB GPIO = %d) =====", k + 1, RGB_LED_GPIO);
        probe_ws2812(RGB_LED_GPIO_CANDIDATE_A);
        probe_ws2812(RGB_LED_GPIO_CANDIDATE_B);
    }

    led_control_init(RGB_LED_GPIO);
    for (int round = 1;; round++) {
        ESP_LOGI("PROBE", "===== LED round %d =====", round);
        ESP_LOGI("PROBE", ">>> RGB RED / GREEN / BLUE on configured GPIO%d", RGB_LED_GPIO);
        for (rgb_color_t c = RGB_RED; c <= RGB_BLUE; c++) {
            led_rgb_set(c);
            vTaskDelay(pdMS_TO_TICKS(700));
        }
        led_rgb_set(RGB_OFF);
        for (int i = 1; i <= LED_COUNT_INDIVIDUAL; i++) {
            if (!led_single_available(i)) continue;
            ESP_LOGI("PROBE", ">>> LED %d ON", i);
            led_single_set(i, true);
            vTaskDelay(pdMS_TO_TICKS(1000));
            led_single_set(i, false);
        }
        ESP_LOGI("PROBE", ">>> ALL ON");
        led_all_set(true);
        vTaskDelay(pdMS_TO_TICKS(1500));
        ESP_LOGI("PROBE", ">>> ALL OFF");
        led_all_set(false);
        vTaskDelay(pdMS_TO_TICKS(1500));
    }
}
#endif

/* =================================================================== RECORD
 * Records training clips through the INMP441 with exactly the processing of
 * NORMAL mode (mic_read: DC blocker + gain), and sends them to the PC over the
 * native USB-Serial/JTAG port (tools/record_commands.py). Protocol:
 *   device -> PC : "VAREADY\n" once per second while idle
 *   PC -> device : 'R' + 1 byte duration in 1/10 s (e.g. 25 = 2.5 s)
 *   device -> PC : "VACLIP" + uint32 n_samples + int16[n] + uint32 sum(uint16)
 * The RGB LED is green while recording. */
#ifdef CONFIG_VA_MODE_RECORD
#include "driver/usb_serial_jtag.h"
#include "driver/uart.h"

/* Two transports, both active: the native USB port (USB-Serial/JTAG) and the
 * "COM" port (UART0 through the board's USB-UART chip, switched to 921600 baud
 * after boot). The device answers on the port the last command came from. */
#define REC_UART       UART_NUM_0
#define REC_UART_BAUD  921600
enum { T_USB = 0, T_UART = 1 };

static void tr_write_all(int t, const void *data, size_t len)
{
    const uint8_t *p = (const uint8_t *)data;
    int fails = 0;
    while (len) {
        int w;
        if (t == T_USB) {
            /* no host reading the native port: give up instead of blocking */
            w = usb_serial_jtag_write_bytes(p, len > 4096 ? 4096 : len, pdMS_TO_TICKS(200));
            if (w <= 0 && ++fails >= 3) return;
        } else {
            w = uart_write_bytes(REC_UART, p, len > 4096 ? 4096 : len);
        }
        if (w <= 0) continue;
        fails = 0;
        p += w;
        len -= w;
    }
    if (t == T_UART) uart_wait_tx_done(REC_UART, pdMS_TO_TICKS(2000));
}

/* read one byte from either port; returns the port it came from, or -1 */
static int tr_read1(uint8_t *b, int timeout_ms)
{
    for (int waited = 0; waited < timeout_ms; waited += 20) {
        if (usb_serial_jtag_read_bytes(b, 1, pdMS_TO_TICKS(10)) == 1) return T_USB;
        if (uart_read_bytes(REC_UART, b, 1, pdMS_TO_TICKS(10)) == 1) return T_UART;
    }
    return -1;
}

static void run_record(void)
{
    led_control_init(RGB_LED_GPIO);
    ESP_ERROR_CHECK(mic_init());
    usb_serial_jtag_driver_config_t cfg = { .tx_buffer_size = 8192, .rx_buffer_size = 256 };
    ESP_ERROR_CHECK(usb_serial_jtag_driver_install(&cfg));
    ESP_LOGI("REC", "RECORD mode: run tools/record_commands.py on the PC (logs now off, "
                    "COM port switches to %d baud)", REC_UART_BAUD);
    vTaskDelay(pdMS_TO_TICKS(100));
    esp_log_level_set("*", ESP_LOG_NONE);      /* keep the binary stream clean */
    ESP_ERROR_CHECK(uart_driver_install(REC_UART, 1024, 8192, 0, NULL, 0));
    ESP_ERROR_CHECK(uart_set_baudrate(REC_UART, REC_UART_BAUD));

    const int max_samples = MIC_SAMPLE_RATE * 6;
    float *f = heap_caps_malloc(MIC_CHUNK_SAMPLES * sizeof(float), MALLOC_CAP_INTERNAL);
    int16_t *clip = heap_caps_malloc(max_samples * sizeof(int16_t), MALLOC_CAP_SPIRAM);
    configASSERT(f && clip);

    for (;;) {
        uint8_t cmd[2];
        int t = tr_read1(cmd, 1000);
        if (t < 0) {
            /* keep the mic running so the DC blocker stays settled */
            mic_read(f, MIC_CHUNK_SAMPLES, NULL);
            tr_write_all(T_USB, "VAREADY\n", 8);
            tr_write_all(T_UART, "VAREADY\n", 8);
            continue;
        }
        if (cmd[0] != 'R') continue;
        if (tr_read1(&cmd[1], 500) != t) continue;
        int samples = cmd[1] * MIC_SAMPLE_RATE / 10;
        if (samples <= 0 || samples > max_samples) continue;

        /* drop audio buffered in the I2S DMA (up to 160 ms old) */
        for (int i = 0; i < 3; i++) mic_read(f, MIC_CHUNK_SAMPLES, NULL);
        led_rgb_set(RGB_GREEN);
        for (int done = 0; done < samples;) {
            int k = samples - done < MIC_CHUNK_SAMPLES ? samples - done : MIC_CHUNK_SAMPLES;
            mic_read(f, k, NULL);
            for (int i = 0; i < k; i++) clip[done + i] = (int16_t)lrintf(f[i]);
            done += k;
        }
        led_rgb_set(RGB_OFF);

        uint32_t sum = 0;
        for (int i = 0; i < samples; i++) sum += (uint16_t)clip[i];
        uint32_t ns = samples;
        tr_write_all(t, "VACLIP", 6);
        tr_write_all(t, &ns, 4);
        tr_write_all(t, clip, samples * sizeof(int16_t));
        tr_write_all(t, &sum, 4);
    }
}
#endif

void app_main(void)
{
    sysmon_mark_baseline();
    print_board_info();
#if defined(CONFIG_VA_MODE_NORMAL)
    run_normal();
#elif defined(CONFIG_VA_MODE_MIC_TEST)
    run_mic_test();
#elif defined(CONFIG_VA_MODE_LED_TEST)
    run_led_test();
#elif defined(CONFIG_VA_MODE_RECORD)
    run_record();
#endif
}
