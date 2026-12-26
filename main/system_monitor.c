#include "system_monitor.h"
#include <string.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"

static const char *TAG = "STATS";

static size_t s_base_internal, s_base_psram;

/* counters since last report (written by the inference task) */
static volatile uint32_t s_chunks, s_active_chunks, s_emb_count, s_cls_count;
static volatile uint64_t s_emb_us, s_cls_us;
static volatile int32_t  s_emb_max_us;
static volatile uint32_t s_prime_count;
static volatile uint64_t s_prime_us;

void sysmon_mark_baseline(void)
{
    s_base_internal = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
    s_base_psram = heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
}

void sysmon_report_memory(const char *when)
{
    size_t free_i = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
    size_t min_i = heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL);
    size_t free_p = heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
    size_t min_p = heap_caps_get_minimum_free_size(MALLOC_CAP_SPIRAM);
    ESP_LOGI("RAM", "[%s] internal: pipeline uses %u B now (peak %u B), free %u KB | "
                    "PSRAM: pipeline uses %u B now (peak %u B), free %u KB",
             when,
             (unsigned)(s_base_internal - free_i), (unsigned)(s_base_internal - min_i), (unsigned)(free_i / 1024),
             (unsigned)(s_base_psram - free_p), (unsigned)(s_base_psram - min_p), (unsigned)(free_p / 1024));
}

static volatile uint32_t s_speech_chunks;
static volatile float s_rms_sum, s_rms_min = 1000, s_rms_max = -1000, s_floor;

void sysmon_count_chunk(bool nn_active, bool speech, float rms_dbfs, float floor_dbfs)
{
    s_chunks++;
    if (nn_active) s_active_chunks++;
    if (speech) s_speech_chunks++;
    s_rms_sum += rms_dbfs;
    if (rms_dbfs < s_rms_min) s_rms_min = rms_dbfs;
    if (rms_dbfs > s_rms_max) s_rms_max = rms_dbfs;
    s_floor = floor_dbfs;
}

void sysmon_add_embedding_us(int32_t us, bool prime)
{
    if (us < 0) return;
    if (prime) {
        s_prime_us += us;
        s_prime_count++;
        return;
    }
    s_emb_us += us;
    s_emb_count++;
    if (us > s_emb_max_us) s_emb_max_us = us;
}

void sysmon_add_classifier_us(int32_t us)
{
    s_cls_us += us;
    s_cls_count++;
}

#if CONFIG_VA_STATS_INTERVAL_S > 0
#define MAX_TASKS 32

static void stats_task(void *arg)
{
    static TaskStatus_t st[MAX_TASKS];
    configRUN_TIME_COUNTER_TYPE prev_idle[2] = { 0, 0 }, prev_audio = 0, prev_inf = 0;
    TaskHandle_t idle[2] = { xTaskGetIdleTaskHandleForCore(0), xTaskGetIdleTaskHandleForCore(1) };
    int64_t prev_t = esp_timer_get_time();
    bool first = true;

    for (;;) {
        vTaskDelay(pdMS_TO_TICKS(CONFIG_VA_STATS_INTERVAL_S * 1000));
        configRUN_TIME_COUNTER_TYPE total;
        UBaseType_t n = uxTaskGetSystemState(st, MAX_TASKS, &total);
        int64_t now = esp_timer_get_time();
        double dt = (double)(now - prev_t);
        prev_t = now;

        configRUN_TIME_COUNTER_TYPE idle_rt[2] = { 0, 0 }, audio_rt = 0, inf_rt = 0;
        for (UBaseType_t i = 0; i < n; i++) {
            if (st[i].xHandle == idle[0]) idle_rt[0] = st[i].ulRunTimeCounter;
            else if (st[i].xHandle == idle[1]) idle_rt[1] = st[i].ulRunTimeCounter;
            else if (strcmp(st[i].pcTaskName, "audio") == 0) audio_rt = st[i].ulRunTimeCounter;
            else if (strcmp(st[i].pcTaskName, "inference") == 0) inf_rt = st[i].ulRunTimeCounter;
        }

        uint32_t chunks = s_chunks, active = s_active_chunks, ne = s_emb_count, nc = s_cls_count;
        uint64_t eus = s_emb_us, cus = s_cls_us;
        int32_t emax = s_emb_max_us;
        uint32_t sp = s_speech_chunks;
        float rsum = s_rms_sum, rmin = s_rms_min, rmax = s_rms_max, flr = s_floor;
        s_speech_chunks = 0;
        s_rms_sum = 0;
        s_rms_min = 1000;
        s_rms_max = -1000;
        uint32_t np = s_prime_count;
        uint64_t pus = s_prime_us;
        s_chunks = s_active_chunks = s_emb_count = s_cls_count = s_prime_count = 0;
        s_emb_us = s_cls_us = s_prime_us = 0;
        s_emb_max_us = 0;

        if (!first) {
            double busy0 = 100.0 * (1.0 - (double)(idle_rt[0] - prev_idle[0]) / dt);
            double busy1 = 100.0 * (1.0 - (double)(idle_rt[1] - prev_idle[1]) / dt);
            double audio = 100.0 * (double)(audio_rt - prev_audio) / dt;
            double inf = 100.0 * (double)(inf_rt - prev_inf) / dt;
            const char *mode = active == 0 ? "IDLE LISTENING (no speech)" : "SPEECH PRESENT";
            ESP_LOGI(TAG, "CPU %s: total %.1f%% of 2 cores (core0 %.1f%%, core1 %.1f%%) | "
                          "audio task %.2f%%, inference task %.2f%% of one core",
                     mode, (busy0 + busy1) / 2.0, busy0, busy1, audio, inf);
            ESP_LOGI(TAG, "chunks %u, NN active %u (%.0f%%) | embedding step avg %.1f ms max %.1f ms (%u) | "
                          "prime avg %.1f ms (%u) | classifier avg %.2f ms (%u)",
                     (unsigned)chunks, (unsigned)active, chunks ? 100.0 * active / chunks : 0.0,
                     ne ? eus / 1000.0 / ne : 0.0, emax / 1000.0, (unsigned)ne,
                     np ? pus / 1000.0 / np : 0.0, (unsigned)np,
                     nc ? cus / 1000.0 / nc : 0.0, (unsigned)nc);
            ESP_LOGI(TAG, "VAD: speech in %u of %u chunks | mic level avg %.1f dBFS (min %.1f, max %.1f) | "
                          "noise floor %.1f dBFS, speech threshold %.1f dBFS",
                     (unsigned)sp, (unsigned)chunks, chunks ? rsum / chunks : 0.0f, rmin, rmax, flr,
                     flr + CONFIG_VA_VAD_MARGIN_DB > CONFIG_VA_VAD_MIN_DBFS ? flr + CONFIG_VA_VAD_MARGIN_DB
                                                                           : (float)CONFIG_VA_VAD_MIN_DBFS);
            sysmon_report_memory("periodic");
        }
        first = false;
        prev_idle[0] = idle_rt[0];
        prev_idle[1] = idle_rt[1];
        prev_audio = audio_rt;
        prev_inf = inf_rt;
    }
}
#endif

void sysmon_start(void)
{
#if CONFIG_VA_STATS_INTERVAL_S > 0
    xTaskCreatePinnedToCore(stats_task, "stats", 3072, NULL, 2, NULL, 0);
#endif
}
