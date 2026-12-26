#include "microphone.h"
#include <math.h>
#include <string.h>
#include "board_config.h"
#include "driver/gpio.h"
#include "driver/i2s_std.h"
#include "esp_log.h"
#include "esp_timer.h"

static const char *TAG = "MIC";

#define DMA_FRAMES   320      /* 20 ms per DMA buffer */
#define DMA_DESC     8        /* 160 ms of buffering: covers inference jitter */

/* MSB-justified samples SD one BCLK earlier than Philips. Measured on this
 * board: Philips read every INMP441 sample one bit late. */
#ifdef CONFIG_VA_MIC_FORMAT_PHILIPS
#define MIC_SLOT_CFG(mode) I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_32BIT, mode)
#define MIC_FORMAT_NAME    "Philips"
#else
#define MIC_SLOT_CFG(mode) I2S_STD_MSB_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_32BIT, mode)
#define MIC_FORMAT_NAME    "MSB-justified"
#endif

static i2s_chan_handle_t s_rx;
static int32_t s_raw[MIC_CHUNK_SAMPLES];
static float   s_dc_x1, s_dc_y1;     /* DC-blocker state */

static esp_err_t open_channel(i2s_slot_mode_t mode, i2s_std_slot_mask_t mask)
{
    i2s_chan_config_t chan_cfg = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_0, I2S_ROLE_MASTER);
    chan_cfg.dma_desc_num = DMA_DESC;
    chan_cfg.dma_frame_num = DMA_FRAMES;
    esp_err_t err = i2s_new_channel(&chan_cfg, NULL, &s_rx);
    if (err != ESP_OK) return err;

    i2s_std_config_t std_cfg = {
        .clk_cfg  = I2S_STD_CLK_DEFAULT_CONFIG(MIC_SAMPLE_RATE),
        .slot_cfg = MIC_SLOT_CFG(mode),
        .gpio_cfg = {
            .mclk = I2S_GPIO_UNUSED,
            .bclk = MIC_I2S_SCK_GPIO,
            .ws   = MIC_I2S_WS_GPIO,
            .dout = I2S_GPIO_UNUSED,
            .din  = MIC_I2S_SD_GPIO,
            .invert_flags = { .mclk_inv = false, .bclk_inv = false, .ws_inv = false },
        },
    };
    std_cfg.slot_cfg.slot_mask = mask;
    err = i2s_channel_init_std_mode(s_rx, &std_cfg);
    gpio_pulldown_en(MIC_I2S_SD_GPIO);   /* INMP441 tri-states SD in the other slot */
    if (err == ESP_OK) err = i2s_channel_enable(s_rx);
    return err;
}

esp_err_t mic_init(void)
{
#ifdef CONFIG_VA_MIC_RIGHT_SLOT
    const i2s_std_slot_mask_t mask = I2S_STD_SLOT_RIGHT;
#else
    const i2s_std_slot_mask_t mask = I2S_STD_SLOT_LEFT;   /* L/R = GND */
#endif
    esp_err_t err = open_channel(I2S_SLOT_MODE_MONO, mask);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "I2S init failed: %s", esp_err_to_name(err));
        return err;
    }
    ESP_LOGI(TAG, "INMP441 initialized: I2S0 %s, %d Hz, 32-bit slot, %s channel, "
                  "SD=GPIO%d SCK=GPIO%d WS=GPIO%d, gain x%d",
             MIC_FORMAT_NAME, MIC_SAMPLE_RATE, mask == I2S_STD_SLOT_RIGHT ? "RIGHT" : "LEFT",
             MIC_I2S_SD_GPIO, MIC_I2S_SCK_GPIO, MIC_I2S_WS_GPIO, CONFIG_VA_MIC_GAIN);
    ESP_LOGI(TAG, "Audio buffer: %d samples (%d ms) per chunk, DMA %d x %d frames (%d ms)",
             MIC_CHUNK_SAMPLES, MIC_CHUNK_SAMPLES * 1000 / MIC_SAMPLE_RATE,
             DMA_DESC, DMA_FRAMES, DMA_DESC * DMA_FRAMES * 1000 / MIC_SAMPLE_RATE);

    /* INMP441 needs ~85 ms after clocks start before data is valid: discard it. */
    float tmp[160];
    for (int i = 0; i < 12; i++) mic_read(tmp, 160, NULL);
    return ESP_OK;
}

void mic_diagnose(int seconds)
{
    ESP_ERROR_CHECK(open_channel(I2S_SLOT_MODE_STEREO, I2S_STD_SLOT_BOTH));
    ESP_LOGI(TAG, "MIC DIAGNOSTIC (%s, stereo) SD=GPIO%d SCK=GPIO%d WS=GPIO%d",
             MIC_FORMAT_NAME, MIC_I2S_SD_GPIO, MIC_I2S_SCK_GPIO, MIC_I2S_WS_GPIO);
    ESP_LOGI(TAG, "Correct alignment: the slot WITHOUT the mic reads one constant word (e.g. ffffffff). "
                  "If its last bit toggles (fffffffe/ffffffff) with the sign of the next sample, "
                  "samples are read one bit late ('sign-leak' then ~100%%).");

    const size_t frames = MIC_CHUNK_SAMPLES / 2;
    for (int it = 0; it < seconds * 2; it++) {
        double sum[2] = { 0, 0 }, mean[2] = { 0, 0 };
        uint32_t low00[2] = { 0, 0 }, lowff[2] = { 0, 0 }, leak = 0, n = 0;
        int32_t first[2][3] = { { 0 } };
        bool got_first = false;
        int32_t prev_right = 0;
        const int64_t t_end = esp_timer_get_time() + 500000;
        while (esp_timer_get_time() < t_end) {
            size_t bytes = 0;
            if (i2s_channel_read(s_rx, s_raw, frames * 2 * sizeof(int32_t), &bytes, portMAX_DELAY) != ESP_OK) continue;
            size_t nf = bytes / (2 * sizeof(int32_t));
            for (size_t i = 0; i < nf; i++) {
                int32_t L = s_raw[2 * i], R = s_raw[2 * i + 1];
                /* does the previous RIGHT word's last bit equal this LEFT sample's sign? */
                if ((prev_right & 1) == ((uint32_t)L >> 31)) leak++;
                prev_right = R;
                for (int ch = 0; ch < 2; ch++) {
                    int32_t w = ch ? R : L;
                    if ((w & 0xFF) == 0x00) low00[ch]++;
                    if ((w & 0xFF) == 0xFF) lowff[ch]++;
                    double v = (double)(w >> 8);
                    sum[ch] += v * v;
                    mean[ch] += v;
                }
            }
            if (!got_first && nf >= 3) {
                for (int k = 0; k < 3; k++) { first[0][k] = s_raw[2 * k]; first[1][k] = s_raw[2 * k + 1]; }
                got_first = true;
            }
            n += nf;
        }
        for (int ch = 0; ch < 2; ch++) {
            double m = mean[ch] / n;
            double var = sum[ch] / n - m * m;
            float db = 20.0f * log10f((float)sqrt(var > 0 ? var : 0) / 8388608.0f + 1e-12f);
            ESP_LOGI(TAG, "%s: level %6.1f dBFS24  DC %9.0f  low=00 %5.1f%%  low=FF %5.1f%%  raw %08lx %08lx %08lx",
                     ch == 0 ? "LEFT " : "RIGHT", db, m, 100.0 * low00[ch] / n, 100.0 * lowff[ch] / n,
                     (unsigned long)first[ch][0], (unsigned long)first[ch][1], (unsigned long)first[ch][2]);
        }
        ESP_LOGI(TAG, "sign-leak %.1f%%", 100.0 * leak / n);
    }
    i2s_channel_disable(s_rx);
    i2s_del_channel(s_rx);
    s_rx = NULL;
}

esp_err_t mic_read(float *out, size_t n, mic_chunk_stats_t *stats)
{
    const float gain = (float)CONFIG_VA_MIC_GAIN / 256.0f;  /* 24-bit -> int16 scale */
    const float R = 0.9975f;                                 /* DC blocker, ~6 Hz corner */
    size_t done = 0;
    double sum_sq = 0, dc_sum = 0;
    float peak = 0;
    uint32_t clipped = 0, zeros = 0;

    while (done < n) {
        size_t want = n - done;
        if (want > MIC_CHUNK_SAMPLES) want = MIC_CHUNK_SAMPLES;
        size_t got_bytes = 0;
        esp_err_t err = i2s_channel_read(s_rx, s_raw, want * sizeof(int32_t), &got_bytes, portMAX_DELAY);
        if (err != ESP_OK) return err;
        size_t got = got_bytes / sizeof(int32_t);

        for (size_t i = 0; i < got; i++) {
            int32_t s24 = s_raw[i] >> 8;            /* 24-bit sample, MSB aligned */
            if (s_raw[i] == 0) zeros++;
            float x = (float)s24;
            dc_sum += x;
            float y = x - s_dc_x1 + R * s_dc_y1;    /* remove INMP441 DC offset */
            s_dc_x1 = x;
            s_dc_y1 = y;
            float v = y * gain;
            if (v > 32767.f)  { v = 32767.f;  clipped++; }
            if (v < -32768.f) { v = -32768.f; clipped++; }
            out[done + i] = v;
            float a = fabsf(v);
            if (a > peak) peak = a;
            sum_sq += (double)v * v;
        }
        done += got;
    }

    if (stats) {
        double rms = sqrt(sum_sq / (double)n);
        stats->rms_dbfs  = 20.0f * log10f((float)rms / 32768.0f + 1e-9f);
        stats->peak_dbfs = 20.0f * log10f(peak / 32768.0f + 1e-9f);
        stats->dc_raw    = (float)(dc_sum / (double)n);
        stats->clipped   = clipped;
        stats->zero_raw  = zeros;
    }
    return ESP_OK;
}
