#include "stream_embedding.h"

#include <cstring>
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_nn.h"
#include "fast_kernels.h"

static const char *TAG = "EMB";

namespace {

constexpr int kMaxCap = 96;
constexpr int kMaxLayers = 64;
constexpr int MEL_STEP = 8;            /* rows per 80 ms chunk */

enum LType { L_PAD, L_CONV, L_LUT, L_POOL };

struct Layer {
    LType type;
    const CapOp *op;
    int8_t *lut;                 /* fused LUT (internal SRAM) */
    int32_t *mult, *shift;       /* internal copies */
    int ctx_rows;                /* rows of the previous window kept (kh-1), 0 = none */
    int ctx_bytes;
    int8_t *ctx;
};

CapOp *s_cap;
Layer s_layers[kMaxLayers];
int s_n_layers;
int s_in_w, s_in_c, s_in_ctx_rows, s_out_c, s_full_rows;
int8_t *s_buf[2];
size_t s_head, s_buf_bytes;
void *s_scratch;
size_t s_scratch_bytes, s_ram;
bool s_ready, s_primed;

void *ialloc(size_t n)
{
    void *p = heap_caps_aligned_alloc(16, n ? n : 16, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (p) s_ram += n;
    return p;
}

size_t r16(size_t n) { return (n + 15) & ~(size_t)15; }

void conv_dims(const Layer &L, int h_in, int w_in, data_dims_t *in, data_dims_t *f, data_dims_t *out,
               conv_params_t *cp)
{
    const CapOp *o = L.op;
    *in = { .width = w_in, .height = h_in, .channels = o->in_c, .extra = 1 };
    *f = { .width = o->kw, .height = o->kh, .channels = o->in_c, .extra = 0 };
    *out = { .width = o->out_w, .height = h_in - (o->kh - 1), .channels = o->out_c, .extra = 1 };
    *cp = { .in_offset = -o->in_zp, .out_offset = o->out_zp,
            .stride = { o->stride_w, o->stride_h }, .padding = { o->pad_w, o->pad_h },
            .dilation = { 0, 0 }, .activation = { o->act_min, o->act_max } };
}

/* Shape walk. stream=false: full window (must reproduce the model's shapes).
 * stream=true: n rows in, contexts prepended. Returns false if not possible. */
bool walk(int n_rows, bool stream, size_t *max_bytes, size_t *max_scratch)
{
    int H = n_rows, W = s_in_w, C = s_in_c;
    for (int i = 0; i < s_n_layers; i++) {
        const Layer &L = s_layers[i];
        const CapOp *o = L.op;
        if (W != o->in_w || C != o->in_c) return false;
        if (!stream && H != o->in_h) return false;
        switch (L.type) {
        case L_PAD:
            W += o->pad_l + o->pad_r;
            break;
        case L_CONV: {
            int Hin = H + ((stream && L.ctx_rows) ? L.ctx_rows : 0);
            if (Hin < o->kh) return false;
            data_dims_t di, df, dout;
            conv_params_t cp;
            conv_dims(L, Hin, W, &di, &df, &dout, &cp);
            int s = esp_nn_get_conv_scratch_size(&di, &df, &dout, &cp);
            if (s > 0 && (size_t)s > *max_scratch) *max_scratch = s;
            H = Hin - (o->kh - 1);
            W = o->out_w;
            C = o->out_c;
            break;
        }
        case L_LUT:
            break;
        case L_POOL:
            if (H % o->ph || W % o->pw) return false;
            H /= o->ph;
            W /= o->pw;
            break;
        }
        if (W != o->out_w || C != o->out_c) return false;
        if (!stream && H != o->out_h) return false;
        size_t b = (size_t)H * W * C;
        if (b > *max_bytes) *max_bytes = b;
    }
    return H == 1 && W == 1 && C == s_out_c;
}

esp_err_t build(int n_cap)
{
    s_n_layers = 0;
    for (int i = 0; i < n_cap; i++) {
        const CapOp *o = &s_cap[i];
        if (s_n_layers >= kMaxLayers) return ESP_ERR_NOT_SUPPORTED;
        Layer &L = s_layers[s_n_layers];
        memset(&L, 0, sizeof(L));
        L.op = o;
        switch (o->type) {
        case CapOp::PAD:
            if (o->pad_t || o->pad_b) return ESP_ERR_NOT_SUPPORTED;      /* time axis must not be padded */
            L.type = L_PAD;
            break;
        case CapOp::CONV:
            if (o->stride_h != 1 || o->stride_w != 1 || o->dil_h != 1 || o->dil_w != 1 || o->pad_h != 0)
                return ESP_ERR_NOT_SUPPORTED;
            L.type = L_CONV;
            L.mult = (int32_t *)ialloc(o->out_c * sizeof(int32_t));
            L.shift = (int32_t *)ialloc(o->out_c * sizeof(int32_t));
            if (!L.mult || !L.shift) return ESP_ERR_NO_MEM;
            memcpy(L.mult, o->mult, o->out_c * sizeof(int32_t));
            memcpy(L.shift, o->shift, o->out_c * sizeof(int32_t));
            L.ctx_rows = o->kh - 1;
            break;
        case CapOp::LEAKY:
        case CapOp::MAXIMUM:
            if (s_n_layers > 0 && s_layers[s_n_layers - 1].type == L_LUT) {
                int8_t *f = s_layers[s_n_layers - 1].lut;          /* fuse: lut = o.lut[prev] */
                for (int v = 0; v < 256; v++) f[v] = o->lut[(uint8_t)f[v]];
                continue;
            }
            L.type = L_LUT;
            L.lut = (int8_t *)ialloc(256);
            if (!L.lut) return ESP_ERR_NO_MEM;
            memcpy(L.lut, o->lut, 256);
            break;
        case CapOp::POOL:
            if (o->ph != o->psh || o->pw != o->psw) return ESP_ERR_NOT_SUPPORTED;
            L.type = L_POOL;
            break;
        default:
            ESP_LOGW(TAG, "op %d not streamable (type %d)", i, (int)o->type);
            return ESP_ERR_NOT_SUPPORTED;
        }
        s_n_layers++;
    }
    if (s_n_layers == 0) return ESP_ERR_NOT_SUPPORTED;

    const CapOp *first = s_layers[0].op;
    s_in_w = first->in_w;
    s_in_c = first->in_c;
    s_out_c = s_layers[s_n_layers - 1].op->out_c;

    /* The first convolution's context is the raw input itself: the caller
     * passes those extra rows (no unaligned copy). Others keep a context. */
    for (int i = 0; i < s_n_layers; i++) {
        if (s_layers[i].type == L_CONV) {
            s_in_ctx_rows = s_layers[i].ctx_rows;
            s_layers[i].ctx_rows = 0;
            break;
        }
        if (s_layers[i].type != L_PAD) return ESP_ERR_NOT_SUPPORTED;
    }
    size_t head = 0;
    for (int i = 0; i < s_n_layers; i++) {
        Layer &L = s_layers[i];
        if (L.type != L_CONV || !L.ctx_rows) continue;
        L.ctx_bytes = L.ctx_rows * L.op->in_w * L.op->in_c;
        if (L.ctx_bytes % 16) return ESP_ERR_NOT_SUPPORTED;            /* keeps conv input 16-B aligned */
        L.ctx = (int8_t *)ialloc(L.ctx_bytes);
        if (!L.ctx) return ESP_ERR_NO_MEM;
        if ((size_t)L.ctx_bytes > head) head = L.ctx_bytes;
    }

    /* full-window walk only validates that the shapes match the model */
    size_t full_bytes = 0, full_scratch = 0;
    if (!walk(first->in_h, false, &full_bytes, &full_scratch)) {
        ESP_LOGW(TAG, "full-window shape walk does not match the model");
        return ESP_ERR_NOT_SUPPORTED;
    }
    s_full_rows = first->in_h;
    size_t max_bytes = (size_t)(MEL_STEP + s_in_ctx_rows) * s_in_w * s_in_c, scratch = 0;
    if (!walk(MEL_STEP + s_in_ctx_rows, true, &max_bytes, &scratch)) {
        ESP_LOGW(TAG, "8-frame streaming step is not shape-consistent");
        return ESP_ERR_NOT_SUPPORTED;
    }
    s_head = r16(head);
    s_buf_bytes = s_head + r16(max_bytes);
    s_buf[0] = (int8_t *)ialloc(s_buf_bytes);
    s_buf[1] = (int8_t *)ialloc(s_buf_bytes);
    s_scratch_bytes = scratch;
    s_scratch = scratch ? ialloc(scratch) : nullptr;
    if (!s_buf[0] || !s_buf[1] || (scratch && !s_scratch)) return ESP_ERR_NO_MEM;
    ESP_LOGI(TAG, "streaming engine: %d layers (%d captured ops), 2 x %u B buffers, scratch %u B, "
                  "input context %d rows, total internal %u B",
             s_n_layers, n_cap, (unsigned)s_buf_bytes, (unsigned)scratch, s_in_ctx_rows, (unsigned)s_ram);
    return ESP_OK;
}

esp_err_t run(const int8_t *rows, int n_rows, int8_t *out)
{
    int8_t *bufs[2] = { s_buf[0] + s_head, s_buf[1] + s_head };
    int ci = 0;
    int8_t *cur = bufs[0];
    int H = n_rows, W = s_in_w, C = s_in_c;
    if ((size_t)H * W * C > s_buf_bytes - s_head) return ESP_ERR_INVALID_SIZE;
    memcpy(cur, rows, (size_t)H * W * C);
    esp_nn_set_conv_scratch_buf(s_scratch);

    for (int i = 0; i < s_n_layers; i++) {
        Layer &L = s_layers[i];
        const CapOp *o = L.op;
        int8_t *dst = bufs[ci ^ 1];
        switch (L.type) {
        case L_PAD: {
            const int Wn = W + o->pad_l + o->pad_r;
            for (int h = 0; h < H; h++) {
                int8_t *d = dst + (size_t)h * Wn * C;
                memset(d, o->pad_value, (size_t)o->pad_l * C);
                memcpy(d + o->pad_l * C, cur + (size_t)h * W * C, (size_t)W * C);
                memset(d + (o->pad_l + W) * C, o->pad_value, (size_t)o->pad_r * C);
            }
            W = Wn;
            ci ^= 1;
            cur = dst;
            break;
        }
        case L_CONV: {
            int8_t *in = cur;
            int Hin = H;
            if (L.ctx_rows) {
                in = cur - L.ctx_bytes;
                memcpy(in, L.ctx, L.ctx_bytes);
                Hin += L.ctx_rows;
                memcpy(L.ctx, in + (size_t)(Hin - L.ctx_rows) * W * C, L.ctx_bytes);
            }
            if (Hin < o->kh) return ESP_ERR_INVALID_SIZE;
            data_dims_t di, df, dout;
            conv_params_t cp;
            conv_dims(L, Hin, W, &di, &df, &dout, &cp);
            quant_data_t q = { .shift = L.shift, .mult = L.mult };
            esp_nn_conv_s8(&di, in, &df, o->filter, o->bias, &dout, dst, &cp, &q);
            H = dout.height;
            W = o->out_w;
            C = o->out_c;
            ci ^= 1;
            cur = dst;
            break;
        }
        case L_LUT: {
            const int8_t *lut = L.lut;
            uint8_t *p = (uint8_t *)cur;
            const size_t n = (size_t)H * W * C;
            size_t k = 0;
            for (; k + 4 <= n; k += 4) {
                uint8_t a = p[k], b = p[k + 1], c = p[k + 2], d = p[k + 3];
                p[k] = lut[a]; p[k + 1] = lut[b]; p[k + 2] = lut[c]; p[k + 3] = lut[d];
            }
            for (; k < n; k++) p[k] = lut[p[k]];
            break;
        }
        case L_POOL: {
            if (H % o->ph || W % o->pw) return ESP_ERR_INVALID_SIZE;
            const int Ho = H / o->ph, Wo = W / o->pw;
            for (int h = 0; h < Ho; h++)
                for (int w = 0; w < Wo; w++) {
                    int8_t *d = dst + ((size_t)h * Wo + w) * C;
                    for (int c = 0; c < C; c++) {
                        int m = -128;
                        for (int y = 0; y < o->ph; y++)
                            for (int x = 0; x < o->pw; x++) {
                                int v = cur[((size_t)(h * o->ph + y) * W + (w * o->pw + x)) * C + c];
                                if (v > m) m = v;
                            }
                        if (m < o->act_min) m = o->act_min;
                        if (m > o->act_max) m = o->act_max;
                        d[c] = (int8_t)m;
                    }
                }
            H = Ho;
            W = Wo;
            ci ^= 1;
            cur = dst;
            break;
        }
        }
    }
    if (H != 1 || W != 1 || C != s_out_c) return ESP_ERR_INVALID_STATE;
    memcpy(out, cur, C);
    return ESP_OK;
}

}  // namespace

extern "C" esp_err_t semb_create(const uint8_t *model_data, tflm_model_t **ref)
{
    s_cap = (CapOp *)heap_caps_calloc(kMaxCap, sizeof(CapOp), MALLOC_CAP_SPIRAM);
    if (!s_cap) return ESP_ERR_NO_MEM;
    fast_capture_enable(s_cap, kMaxCap);
    *ref = tflm_model_create("embedding_model_int8 (reference)", model_data, false);
    const int n = fast_capture_disable();
    if (!*ref) return ESP_FAIL;
    if (n <= 0) {
        ESP_LOGW(TAG, "operator capture failed (%d)", n);
        return ESP_ERR_NOT_SUPPORTED;
    }
    esp_err_t err = build(n);
    s_ready = err == ESP_OK;
    return err;
}

extern "C" int semb_input_context_rows(void) { return s_in_ctx_rows; }

extern "C" int semb_prime_rows(void)
{
    const int steps = (s_full_rows - s_in_ctx_rows + MEL_STEP - 1) / MEL_STEP;   /* 10 */
    return steps * MEL_STEP + s_in_ctx_rows;                                        /* 82 */
}

/* Prime = plain 8-row steps over the last 82 rows, starting from whatever is
 * in the contexts. Every activation whose receptive field lies inside the
 * rows fed is exact, and the final output's receptive field is the last 76
 * rows, so after ceil((76-2)/8) = 10 steps the output is exact. */
extern "C" esp_err_t semb_prime(const int8_t *rows, int n_rows, int8_t out[96])
{
    if (!s_ready) return ESP_ERR_INVALID_STATE;
    if (n_rows != semb_prime_rows()) return ESP_ERR_INVALID_SIZE;
    s_primed = false;
    const int step_rows = MEL_STEP + s_in_ctx_rows;
    esp_err_t err = ESP_OK;
    for (int r = 0; r + step_rows <= n_rows && err == ESP_OK; r += MEL_STEP) {
        err = run(rows + (size_t)r * s_in_w * s_in_c, step_rows, out);
    }
    s_primed = err == ESP_OK;
    return err;
}

extern "C" esp_err_t semb_step(const int8_t *rows, int n_rows, int8_t out[96])
{
    if (!s_ready || !s_primed) return ESP_ERR_INVALID_STATE;
    esp_err_t err = run(rows, n_rows, out);
    if (err != ESP_OK) s_primed = false;
    return err;
}
extern "C" bool semb_primed(void) { return s_primed; }
extern "C" void semb_invalidate(void) { s_primed = false; }
extern "C" size_t semb_ram_bytes(void) { return s_ram; }
