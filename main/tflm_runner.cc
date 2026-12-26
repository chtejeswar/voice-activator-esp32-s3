#include "tflm_runner.h"

#include <new>
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_profiler_interface.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"
#include "esp_timer.h"
#include <cstring>
#include "fast_kernels.h"

static const char *TAG = "MODEL";

/* Every operator used by: embedding_model_int8, hello_esp (float, converted
 * from ONNX) and the Keras-trained command model. */
using Resolver = tflite::MicroMutableOpResolver<28>;

static Resolver *get_resolver()
{
    static Resolver *r = nullptr;
    if (r) return r;
    static uint8_t storage[sizeof(Resolver)] __attribute__((aligned(16)));
    r = new (storage) Resolver();
    r->AddConv2D(tflite::Register_CONV_2D_CAP());
    r->AddPad(tflite::Register_PAD_CAP());
    r->AddLeakyRelu(tflite::Register_LEAKY_RELU_LUT());   /* LUT: bit-exact, ~50x faster */
    r->AddMaximum(tflite::Register_MAXIMUM_LUT());
    r->AddMinimum();
    r->AddMaxPool2D(tflite::Register_MAX_POOL_2D_CAP());
    r->AddQuantize();
    r->AddDequantize();
    r->AddReshape();
    r->AddTranspose();
    r->AddFullyConnected();
    r->AddMean();
    r->AddSub();
    r->AddMul();
    r->AddAdd();
    r->AddSqrt();
    r->AddRsqrt();
    r->AddDiv();
    r->AddSquaredDifference();
    r->AddLogistic();
    r->AddRelu();
    r->AddSoftmax();
    r->AddShape();
    r->AddStridedSlice();
    r->AddPack();
    r->AddExpandDims();
    r->AddSquare();
    r->AddBatchMatMul();
    return r;
}

/* Per-operator-type timer (esp_timer, us). Active only while `enabled`. */
class OpProfiler : public tflite::MicroProfilerInterface {
public:
    static constexpr int kMaxTags = 24;
    bool enabled = false;
    int n_tags = 0;
    const char *tags[kMaxTags];
    int64_t us[kMaxTags];
    int count[kMaxTags];
    int64_t t0[4];
    int t_tag[4];
    int depth = 0;

    void clear() { n_tags = 0; depth = 0; }
    uint32_t BeginEvent(const char *tag) override
    {
        if (!enabled || depth >= 4) return 0;
        int k = 0;
        while (k < n_tags && strcmp(tags[k], tag) != 0) k++;
        if (k == n_tags) {
            if (n_tags == kMaxTags) return 0;
            tags[k] = tag; us[k] = 0; count[k] = 0; n_tags++;
        }
        t_tag[depth] = k;
        t0[depth] = esp_timer_get_time();
        return (uint32_t)(++depth);
    }
    void EndEvent(uint32_t h) override
    {
        if (!enabled || h == 0 || (int)h != depth) return;
        depth--;
        us[t_tag[depth]] += esp_timer_get_time() - t0[depth];
        count[t_tag[depth]]++;
    }
};

struct tflm_model {
    const char *name;
    const tflite::Model *model;
    tflite::MicroInterpreter *interp;
    uint8_t *arena;
    size_t arena_size;
    bool internal;
    OpProfiler *prof;
    uint8_t *pers;
};

static tflite::MicroInterpreter *finish(tflite::MicroInterpreter *it, void *mem)
{
    fast_capture_restart();   /* only the last (kept) allocation is recorded */
    if (it->AllocateTensors() != kTfLiteOk) {
        it->~MicroInterpreter();
        heap_caps_free(mem);
        return nullptr;
    }
    return it;
}

static tflite::MicroInterpreter *try_alloc(const tflite::Model *model, uint8_t *arena, size_t size,
                                           OpProfiler *prof = nullptr)
{
    void *mem = heap_caps_malloc(sizeof(tflite::MicroInterpreter), MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (!mem) return nullptr;
    return finish(new (mem) tflite::MicroInterpreter(model, *get_resolver(), arena, size, nullptr, prof), mem);
}

/* Split arena: persistent data (tensor structs, quant params, op data, LUTs)
 * in one buffer, activations + kernel scratch in another. */
static tflite::MicroInterpreter *try_alloc_split(const tflite::Model *model, uint8_t *pers, size_t pers_size,
                                                 uint8_t *act, size_t act_size, OpProfiler *prof = nullptr)
{
    tflite::MicroAllocator *alloc = tflite::MicroAllocator::Create(pers, pers_size, act, act_size);
    if (!alloc) return nullptr;
    void *mem = heap_caps_malloc(sizeof(tflite::MicroInterpreter), MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (!mem) return nullptr;
    return finish(new (mem) tflite::MicroInterpreter(model, *get_resolver(), alloc, nullptr, prof), mem);
}

static void free_interp(tflite::MicroInterpreter *it)
{
    if (!it) return;
    it->~MicroInterpreter();
    heap_caps_free(it);
}

static size_t align16(size_t n) { return (n + 15) & ~(size_t)15; }

static uint8_t *alloc_caps(size_t n, uint32_t caps)
{
    return (uint8_t *)heap_caps_aligned_alloc(16, n, caps | MALLOC_CAP_8BIT);
}

extern "C" tflm_model_t *tflm_model_create(const char *name, const uint8_t *data, bool prefer_internal)
{
    const tflite::Model *model = tflite::GetModel(data);
    if (model->version() != TFLITE_SCHEMA_VERSION) {
        ESP_LOGE(TAG, "%s: schema v%lu, expected v%d", name, (unsigned long)model->version(), TFLITE_SCHEMA_VERSION);
        return nullptr;
    }

    /* 1) trial run in PSRAM with a generous arena to learn the exact size */
    const size_t trial_size = 1024 * 1024;
    uint8_t *trial = alloc_caps(trial_size, MALLOC_CAP_SPIRAM);
    if (!trial) {
        ESP_LOGE(TAG, "%s: no PSRAM for trial arena", name);
        return nullptr;
    }
    tflite::MicroInterpreter *it = try_alloc(model, trial, trial_size);
    if (!it) {
        ESP_LOGE(TAG, "%s: AllocateTensors failed (unsupported op or corrupt model?)", name);
        heap_caps_free(trial);
        return nullptr;
    }
    const size_t need = it->arena_used_bytes();
    free_interp(it);
    heap_caps_free(trial);

    OpProfiler *prof = new (heap_caps_malloc(sizeof(OpProfiler), MALLOC_CAP_SPIRAM)) OpProfiler();
    uint8_t *arena = nullptr, *pers = nullptr;
    size_t size = align16(need + 1024), act_size = 0, pers_size = 0;
    const char *where = "PSRAM";
    bool internal = false;

    /* 2a) whole arena in internal SRAM */
    if (prefer_internal && (arena = alloc_caps(size, MALLOC_CAP_INTERNAL)) != nullptr) {
        it = try_alloc(model, arena, size, prof);
        if (it) { internal = true; where = "internal SRAM"; act_size = size; }
        else { heap_caps_free(arena); arena = nullptr; }
    }

    /* 2b) split: activations in internal SRAM, persistent part in PSRAM.
     * The persistent allocator fills its buffer from the tail, so its size is
     * measured with a fill pattern; activations = total - persistent. */
    if (!internal && prefer_internal) {
        const size_t probe = need + 4096;
        uint8_t *p = alloc_caps(probe, MALLOC_CAP_SPIRAM);
        uint8_t *a = alloc_caps(need + 4096, MALLOC_CAP_SPIRAM);
        size_t pers_used = 0, total_used = 0;
        if (p && a) {
            memset(p, 0xA5, probe);
            tflite::MicroInterpreter *t = try_alloc_split(model, p, probe, a, need + 4096);
            if (t) {
                total_used = t->arena_used_bytes();
                size_t k = 0;
                while (k < probe && p[k] == 0xA5) k++;
                pers_used = probe - k;
                free_interp(t);
            }
        }
        if (p) heap_caps_free(p);
        if (a) heap_caps_free(a);

        if (pers_used && total_used > pers_used) {
            pers_size = align16(pers_used + 1024);
            pers = alloc_caps(pers_size, MALLOC_CAP_SPIRAM);
            for (size_t extra = 512; pers && extra <= 8192 && !internal; extra *= 2) {
                act_size = align16(total_used - pers_used + extra);
                arena = alloc_caps(act_size, MALLOC_CAP_INTERNAL);
                if (!arena) break;
                it = try_alloc_split(model, pers, pers_size, arena, act_size, prof);
                if (it) { internal = true; where = "internal SRAM (activations) + PSRAM (persistent)"; }
                else { heap_caps_free(arena); arena = nullptr; }
            }
            if (!internal && pers) { heap_caps_free(pers); pers = nullptr; }
        }
        if (!internal) {
            ESP_LOGW(TAG, "%s: activations (%u B) do not fit internal SRAM (largest free block %u B) -> PSRAM (slower)",
                     name, (unsigned)(total_used - pers_used),
                     (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
        }
    }

    /* 2c) everything in PSRAM */
    if (!internal) {
        act_size = size;
        arena = alloc_caps(size, MALLOC_CAP_SPIRAM);
        if (!arena) {
            ESP_LOGE(TAG, "%s: cannot allocate %u B arena", name, (unsigned)size);
            return nullptr;
        }
        it = try_alloc(model, arena, size, prof);
        if (!it) {
            heap_caps_free(arena);
            ESP_LOGE(TAG, "%s: AllocateTensors failed in final arena", name);
            return nullptr;
        }
    }

    auto *m = (tflm_model_t *)heap_caps_calloc(1, sizeof(tflm_model_t), MALLOC_CAP_INTERNAL);
    m->name = name;
    m->model = model;
    m->interp = it;
    m->arena = arena;
    m->arena_size = act_size + pers_size;
    m->internal = internal;
    m->prof = prof;
    m->pers = pers;
    if (pers) {
        ESP_LOGI(TAG, "%s loaded: activations %u B in internal SRAM, persistent %u B in PSRAM (%u ops)", name,
                 (unsigned)act_size, (unsigned)pers_size, (unsigned)model->subgraphs()->Get(0)->operators()->size());
    } else {
        ESP_LOGI(TAG, "%s loaded: arena %u B in %s (%u ops)", name, (unsigned)act_size, where,
                 (unsigned)model->subgraphs()->Get(0)->operators()->size());
    }
    return m;
}

static esp_err_t fill(TfLiteTensor *t, tflm_tensor_t *out)
{
    if (!t) return ESP_ERR_INVALID_ARG;
    out->data = t->data.raw;
    out->type = t->type == kTfLiteFloat32 ? TFLM_F32 : (t->type == kTfLiteInt8 ? TFLM_INT8 : TFLM_OTHER);
    out->ndims = t->dims->size;
    for (int i = 0; i < t->dims->size && i < 6; i++) out->dims[i] = t->dims->data[i];
    out->bytes = t->bytes;
    out->scale = t->params.scale;
    out->zero_point = t->params.zero_point;
    return ESP_OK;
}

extern "C" esp_err_t tflm_model_input(tflm_model_t *m, int i, tflm_tensor_t *out)
{
    return fill(m->interp->input(i), out);
}

extern "C" esp_err_t tflm_model_output(tflm_model_t *m, int i, tflm_tensor_t *out)
{
    return fill(m->interp->output(i), out);
}

extern "C" esp_err_t tflm_model_invoke(tflm_model_t *m)
{
    return m->interp->Invoke() == kTfLiteOk ? ESP_OK : ESP_FAIL;
}

extern "C" void tflm_model_profile(tflm_model_t *m)
{
    OpProfiler *p = m->prof;
    if (!p) return;
    p->clear();
    p->enabled = true;
    const int64_t t0 = esp_timer_get_time();
    TfLiteStatus st = m->interp->Invoke();
    const int64_t total = esp_timer_get_time() - t0;
    p->enabled = false;
    ESP_LOGI(TAG, "%s profile (1 inference, %s arena): total %.1f ms%s", m->name,
             m->internal ? "internal" : "PSRAM", total / 1000.0, st == kTfLiteOk ? "" : " [INVOKE FAILED]");
    for (int i = 0; i < p->n_tags; i++) {
        ESP_LOGI(TAG, "  %-20s x%-3d %8.2f ms  %5.1f%%", p->tags[i], p->count[i], p->us[i] / 1000.0,
                 total ? 100.0 * p->us[i] / total : 0.0);
    }
}

extern "C" void tflm_model_destroy(tflm_model_t *m)
{
    if (!m) return;
    free_interp(m->interp);
    heap_caps_free(m->arena);
    if (m->pers) heap_caps_free(m->pers);
    if (m->prof) { m->prof->~OpProfiler(); heap_caps_free(m->prof); }
    heap_caps_free(m);
}

extern "C" size_t tflm_model_arena_bytes(const tflm_model_t *m) { return m->arena_size; }
extern "C" bool tflm_model_arena_internal(const tflm_model_t *m) { return m->internal; }