#include "speech_embedding.h"
#include <math.h>
#include <string.h>
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "tflm_runner.h"
#include "stream_embedding.h"
#include <stdlib.h>

static const char *TAG = "EMB";

extern const uint8_t embedding_model_start[] asm("_binary_embedding_model_int8_tflite_start");

#define MEL_RING_CHUNKS   22
#define MEL_RING_FRAMES   (MEL_RING_CHUNKS * MEL_FRAMES_PER_CHUNK)   /* 176 frames */
#define EMB_RING          32
#define EMB_PRIME_FRAMES  82      /* rows a streamed prime reads (10 steps x 8 + 2) */

static tflm_model_t *s_model;
static tflm_tensor_t s_in, s_out;

static float   (*s_mel)[MEL_BINS];          /* [MEL_RING_FRAMES][32] */
static uint32_t s_total_frames;              /* frames ever pushed   */

static float   (*s_emb)[EMB_DIM];           /* [EMB_RING][96]       */
static uint32_t *s_emb_chunk;                /* chunk id per slot, UINT32_MAX = empty */
static float     s_background[EMB_DIM];
static bool      s_have_background;

/* Streaming engine state */
static bool     s_stream;                    /* engine built and self-test passed */
static uint32_t s_stream_chunk;              /* chunk of the last streamed embedding */
static int8_t  *s_q;                         /* quantised input rows [82][32] */
static bool     s_last_prime;                /* last emb_compute() was a full prime */

bool emb_last_was_prime(void) { return s_last_prime; }

static uint32_t s_rng = 0x12345678u;
static uint32_t rnd(void) { s_rng = s_rng * 1664525u + 1013904223u; return s_rng >> 8; }

/* Compare the streaming engine with full TFLM inference on K consecutive
 * windows of random int8 input (bit-exactness test, also gives timings). */
static bool stream_self_test(void)
{
    const int K = 6, ctx = semb_input_context_rows(), P = semb_prime_rows();
    const int lead = P - EMB_MEL_FRAMES;                   /* extra rows the prime reads (6) */
    const int rows = P + MEL_FRAMES_PER_CHUNK * K;
    int8_t *seq = heap_caps_malloc(rows * MEL_BINS, MALLOC_CAP_SPIRAM);
    if (!seq) return false;
    for (int i = 0; i < rows * MEL_BINS; i++) seq[i] = (int8_t)(rnd() & 0xff);

    int mismatches = 0, max_diff = 0;
    int64_t t_prime = 0, t_step = 0, t_ref = 0;
    int8_t got[EMB_DIM];
    for (int k = 0; k <= K; k++) {
        const int8_t *win = seq + (size_t)(lead + k * MEL_FRAMES_PER_CHUNK) * MEL_BINS;   /* 76-row window */
        memcpy(s_in.data, win, EMB_MEL_FRAMES * MEL_BINS);
        int64_t t0 = esp_timer_get_time();
        if (tflm_model_invoke(s_model) != ESP_OK) { heap_caps_free(seq); return false; }
        t_ref += esp_timer_get_time() - t0;

        t0 = esp_timer_get_time();
        esp_err_t err;
        if (k == 0) {
            err = semb_prime(seq, P, got);
            t_prime = esp_timer_get_time() - t0;
        } else {
            const int8_t *r = win + (size_t)(EMB_MEL_FRAMES - MEL_FRAMES_PER_CHUNK - ctx) * MEL_BINS;
            err = semb_step(r, MEL_FRAMES_PER_CHUNK + ctx, got);
            t_step += esp_timer_get_time() - t0;
        }
        if (err != ESP_OK) {
            ESP_LOGE(TAG, "streaming engine error %s at window %d", esp_err_to_name(err), k);
            heap_caps_free(seq);
            return false;
        }
        const int8_t *ref = (const int8_t *)s_out.data;
        for (int i = 0; i < EMB_DIM; i++) {
            int d = abs(got[i] - ref[i]);
            if (d) mismatches++;
            if (d > max_diff) max_diff = d;
        }
    }
    heap_caps_free(seq);
    ESP_LOGI(TAG, "streaming self-test vs TFLM: %d windows x %d values, %d mismatches (max diff %d) -> %s",
             K + 1, EMB_DIM, mismatches, max_diff, mismatches == 0 ? "BIT-EXACT" : "FAILED");
    ESP_LOGI(TAG, "timing (one core, at boot): TFLM full window %.1f ms | engine prime (10 steps) %.1f ms | "
                  "engine step %.1f ms",
             t_ref / 1000.0 / (K + 1), t_prime / 1000.0, t_step / 1000.0 / K);
    semb_invalidate();
    return mismatches == 0;
}
esp_err_t emb_init(void)
{
    /* Reference TFLM model (arena in PSRAM) + streaming engine built from its
     * prepared operators. The engine needs ~120 KB internal SRAM instead of
     * TFLM's ~250 KB and computes only the new rows of each layer. */
    esp_err_t serr = semb_create(embedding_model_start, &s_model);
    if (!s_model) return ESP_FAIL;

    s_mel = heap_caps_calloc(MEL_RING_FRAMES, sizeof(*s_mel), MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    s_emb = heap_caps_calloc(EMB_RING, sizeof(*s_emb), MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    s_emb_chunk = heap_caps_malloc(EMB_RING * sizeof(uint32_t), MALLOC_CAP_INTERNAL);
    s_q = heap_caps_malloc(EMB_PRIME_FRAMES * MEL_BINS, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (!s_mel || !s_emb || !s_emb_chunk || !s_q) return ESP_ERR_NO_MEM;
    memset(s_emb_chunk, 0xff, EMB_RING * sizeof(uint32_t));
    tflm_model_input(s_model, 0, &s_in);
    tflm_model_output(s_model, 0, &s_out);

    int in_elems = 1, out_elems = 1;
    for (int i = 0; i < s_in.ndims; i++) in_elems *= s_in.dims[i];
    for (int i = 0; i < s_out.ndims; i++) out_elems *= s_out.dims[i];
    if (in_elems != EMB_MEL_FRAMES * MEL_BINS || out_elems != EMB_DIM ||
        s_in.type != TFLM_INT8 || s_out.type != TFLM_INT8) {
        ESP_LOGE(TAG, "unexpected embedding model I/O (%d in, %d out, int8 expected)", in_elems, out_elems);
        return ESP_ERR_INVALID_STATE;
    }
    ESP_LOGI(TAG, "embedding model: in int8 [76x32] scale=%g zp=%d, out int8 [96] scale=%g zp=%d",
             s_in.scale, s_in.zero_point, s_out.scale, s_out.zero_point);

    if (serr == ESP_OK && semb_prime_rows() != EMB_PRIME_FRAMES) serr = ESP_ERR_INVALID_SIZE;
    if (serr == ESP_OK) {
        s_stream = stream_self_test();
        if (s_stream) {
            tflm_model_destroy(s_model);     /* reference no longer needed: frees its PSRAM arena */
            s_model = NULL;
            s_in.data = s_out.data = NULL;   /* scale / zero point stay valid */
        }
    } else {
        ESP_LOGW(TAG, "streaming engine unavailable (%s)", esp_err_to_name(serr));
    }
    if (!s_stream) {
        ESP_LOGW(TAG, "FALLBACK: full TFLM inference per chunk (slow, PSRAM arena)");
        tflm_model_profile(s_model);
    }
    return ESP_OK;
}

uint32_t emb_push_mel_chunk(const float mel[MEL_FRAMES_PER_CHUNK][MEL_BINS])
{
    for (int f = 0; f < MEL_FRAMES_PER_CHUNK; f++) {
        memcpy(s_mel[s_total_frames % MEL_RING_FRAMES], mel[f], sizeof(float) * MEL_BINS);
        s_total_frames++;
    }
    return s_total_frames / MEL_FRAMES_PER_CHUNK - 1;
}

bool emb_can_compute(uint32_t c)
{
    uint32_t end = (c + 1) * MEL_FRAMES_PER_CHUNK;          /* exclusive */
    if (end < EMB_PRIME_FRAMES || end > s_total_frames) return false;
    uint32_t start = end - EMB_PRIME_FRAMES;           /* a prime reads 6 frames more than a window */
    return s_total_frames - start <= MEL_RING_FRAMES;
}

static void quantize_frames(uint32_t first_frame, int n, int8_t *dst)
{
    const float inv = 1.0f / s_in.scale;
    for (int f = 0; f < n; f++) {
        const float *src = s_mel[(first_frame + f) % MEL_RING_FRAMES];
        for (int m = 0; m < MEL_BINS; m++) {
            int q = (int)lrintf(src[m] * inv) + s_in.zero_point;
            dst[f * MEL_BINS + m] = (int8_t)(q < -128 ? -128 : (q > 127 ? 127 : q));
        }
    }
}

int32_t emb_compute(uint32_t c)
{
    if (!emb_can_compute(c)) return -1;
    const int64_t t0 = esp_timer_get_time();
    const uint32_t start = (c + 1) * MEL_FRAMES_PER_CHUNK - EMB_MEL_FRAMES;
    int8_t q_out[EMB_DIM];
    const int8_t *q = q_out;

    s_last_prime = false;
    if (s_stream) {
        esp_err_t err;
        if (semb_primed() && c == s_stream_chunk + 1) {
            const int ctx = semb_input_context_rows();
            const int n = MEL_FRAMES_PER_CHUNK + ctx;
            quantize_frames(start + EMB_MEL_FRAMES - n, n, s_q);
            err = semb_step(s_q, n, q_out);
        } else {
            s_last_prime = true;
            quantize_frames(start - (EMB_PRIME_FRAMES - EMB_MEL_FRAMES), EMB_PRIME_FRAMES, s_q);
            err = semb_prime(s_q, EMB_PRIME_FRAMES, q_out);
        }
        if (err != ESP_OK) {
            ESP_LOGE(TAG, "streaming embedding failed: %s", esp_err_to_name(err));
            semb_invalidate();
            return -1;
        }
        s_stream_chunk = c;
    } else {
        quantize_frames(start, EMB_MEL_FRAMES, (int8_t *)s_in.data);
        if (tflm_model_invoke(s_model) != ESP_OK) {
            ESP_LOGE(TAG, "embedding invoke failed");
            return -1;
        }
        q = (const int8_t *)s_out.data;
    }

    const int slot = c % EMB_RING;
    float *e = s_emb[slot];
    for (int i = 0; i < EMB_DIM; i++) e[i] = (q[i] - s_out.zero_point) * s_out.scale;
    s_emb_chunk[slot] = c;
    return (int32_t)(esp_timer_get_time() - t0);
}
void emb_set_background_from(uint32_t c)
{
    const int slot = c % EMB_RING;
    if (s_emb_chunk[slot] != c) return;
    memcpy(s_background, s_emb[slot], sizeof(s_background));
    s_have_background = true;
}

bool emb_has_background(void) { return s_have_background; }

void emb_build_window(uint32_t last, uint32_t first_valid, float out[EMB_WINDOW][EMB_DIM])
{
    for (int i = 0; i < EMB_WINDOW; i++) {
        int64_t c = (int64_t)last - (EMB_WINDOW - 1) + i;
        const float *src = s_background;
        if (c >= 0 && c >= (int64_t)first_valid) {
            const int slot = (uint32_t)c % EMB_RING;
            if (s_emb_chunk[slot] == (uint32_t)c) src = s_emb[slot];
        }
        memcpy(out[i], src, sizeof(float) * EMB_DIM);
    }
}

size_t emb_ram_bytes(void)
{
    return MEL_RING_FRAMES * sizeof(*s_mel) + EMB_RING * (sizeof(*s_emb) + sizeof(uint32_t)) +
           (s_stream ? semb_ram_bytes() : (s_model ? tflm_model_arena_bytes(s_model) : 0));
}
