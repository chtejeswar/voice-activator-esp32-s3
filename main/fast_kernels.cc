/*
 * Lookup-table replacements for two int8 element-wise TFLM kernels.
 *
 * Measured on hardware: the embedding model spent most of its 441 ms in the
 * *reference* int8 LEAKY_RELU (per-element MultiplyByQuantizedMultiplier, no
 * ESP-NN version exists). An int8 input has only 256 possible values, so the
 * exact output for each of them is computed ONCE in Prepare with TFLM's own
 * reference code and Eval becomes one table read per element.
 * Result is bit-identical to the stock kernels.
 *
 * MAXIMUM(x, const) on int8 in TFLM compares the raw int8 codes, so
 * lut[v] = max(v, c) is also bit-identical. Any other MAXIMUM shape/type falls
 * back to the stock kernel.
 */
#include "fast_kernels.h"

#include <cstring>
#include "tensorflow/lite/micro/kernels/internal/reference/leaky_relu.h"
#include "tensorflow/lite/micro/kernels/internal/runtime_shape.h"
#include "tensorflow/lite/micro/kernels/internal/types.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/leaky_relu.h"
#include "tensorflow/lite/micro/kernels/maximum_minimum.h"
#include "tensorflow/lite/micro/kernels/micro_ops.h"
#include "tensorflow/lite/micro/micro_context.h"
#include "tensorflow/lite/micro/kernels/conv.h"
#include "tensorflow/lite/micro/micro_common.h"

/* ---------------------------------------------------------------- capture */
static CapOp *g_cap;
static int g_cap_max, g_cap_n;
static bool g_cap_overflow;

void fast_capture_enable(CapOp *ops, int max_ops) { g_cap = ops; g_cap_max = max_ops; g_cap_n = 0; g_cap_overflow = false; }
void fast_capture_restart(void) { g_cap_n = 0; g_cap_overflow = false; }
int fast_capture_disable(void)
{
    int n = g_cap_overflow ? -1 : g_cap_n;
    g_cap = nullptr;
    return n;
}

namespace tflite {
namespace {

/* New record with the node's input-0 / output-0 shapes (4-D NHWC assumed;
 * anything else is recorded as UNSUPPORTED). */
CapOp *cap_new(TfLiteContext *context, TfLiteNode *node, CapOp::Type type)
{
    if (!g_cap) return nullptr;
    if (g_cap_n >= g_cap_max) { g_cap_overflow = true; return nullptr; }
    CapOp *c = &g_cap[g_cap_n++];
    memset(c, 0, sizeof(*c));
    c->type = type;
    MicroContext *mc = GetMicroContext(context);
    TfLiteTensor *in = mc->AllocateTempInputTensor(node, 0);
    TfLiteTensor *out = mc->AllocateTempOutputTensor(node, 0);
    if (in && out && in->dims->size == 4 && out->dims->size == 4 && in->dims->data[0] == 1 &&
        in->type == kTfLiteInt8 && out->type == kTfLiteInt8) {
        c->in_h = in->dims->data[1]; c->in_w = in->dims->data[2]; c->in_c = in->dims->data[3];
        c->out_h = out->dims->data[1]; c->out_w = out->dims->data[2]; c->out_c = out->dims->data[3];
        c->out_zp = out->params.zero_point;
    } else {
        c->type = CapOp::UNSUPPORTED;
    }
    if (in) mc->DeallocateTempTfLiteTensor(in);
    if (out) mc->DeallocateTempTfLiteTensor(out);
    return c;
}

/* ---------------------------------------------------------------- LEAKY_RELU */
struct LeakyLutData {
    LeakyReluOpData base;      /* must be first: LeakyReluPrepare fills it */
    bool use_lut;
    int8_t lut[256];
};

TFLMRegistration g_leaky_orig;

void *LeakyInit(TfLiteContext *context, const char *, size_t)
{
    void *p = context->AllocatePersistentBuffer(context, sizeof(LeakyLutData));
    if (p) memset(p, 0, sizeof(LeakyLutData));
    return p;
}

TfLiteStatus LeakyPrepare(TfLiteContext *context, TfLiteNode *node)
{
    TF_LITE_ENSURE_OK(context, micro::LeakyReluPrepare(context, node));
    auto *d = static_cast<LeakyLutData *>(node->user_data);
    MicroContext *mc = GetMicroContext(context);
    TfLiteTensor *in = mc->AllocateTempInputTensor(node, 0);
    TF_LITE_ENSURE(context, in != nullptr);
    d->use_lut = in->type == kTfLiteInt8;
    mc->DeallocateTempTfLiteTensor(in);
    if (!d->use_lut) return kTfLiteOk;

    LeakyReluParams p = {};
    p.input_offset = d->base.input_zero_point;
    p.output_offset = d->base.output_zero_point;
    p.output_multiplier_alpha = d->base.output_multiplier_alpha;
    p.output_shift_alpha = d->base.output_shift_alpha;
    p.output_multiplier_identity = d->base.output_multiplier_identity;
    p.output_shift_identity = d->base.output_shift_identity;

    int8_t all[256];
    for (int i = 0; i < 256; i++) all[i] = (int8_t)(i - 128);
    int8_t res[256];
    const RuntimeShape shape(1, 256);
    micro::reference_ops::QuantizeLeakyRelu(p, shape, all, shape, res);
    for (int i = 0; i < 256; i++) d->lut[(uint8_t)all[i]] = res[i];
    if (CapOp *c = cap_new(context, node, CapOp::LEAKY)) c->lut = d->lut;
    return kTfLiteOk;
}

TfLiteStatus LeakyEval(TfLiteContext *context, TfLiteNode *node)
{
    auto *d = static_cast<LeakyLutData *>(node->user_data);
    if (!d->use_lut) return g_leaky_orig.invoke(context, node);
    const TfLiteEvalTensor *in = micro::GetEvalInput(context, node, 0);
    TfLiteEvalTensor *out = micro::GetEvalOutput(context, node, 0);
    const uint8_t *src = reinterpret_cast<const uint8_t *>(micro::GetTensorData<int8_t>(in));
    int8_t *dst = micro::GetTensorData<int8_t>(out);
    const int64_t n = micro::NumElements(in);
    const int8_t *lut = d->lut;
    for (int64_t i = 0; i < n; i++) dst[i] = lut[src[i]];
    return kTfLiteOk;
}

/* ---------------------------------------------------------------- MAXIMUM */
struct MaxLutData {
    bool use_lut;
    int var_input;             /* index of the non-constant input */
    int8_t lut[256];
};

TFLMRegistration g_max_orig;

void *MaxInit(TfLiteContext *context, const char *, size_t)
{
    void *p = context->AllocatePersistentBuffer(context, sizeof(MaxLutData));
    if (p) memset(p, 0, sizeof(MaxLutData));
    return p;
}

TfLiteStatus MaxPrepare(TfLiteContext *context, TfLiteNode *node)
{
    auto *d = static_cast<MaxLutData *>(node->user_data);
    d->use_lut = false;
    if (node->inputs->size != 2) return kTfLiteOk;
    MicroContext *mc = GetMicroContext(context);
    TfLiteTensor *a = mc->AllocateTempInputTensor(node, 0);
    TfLiteTensor *b = mc->AllocateTempInputTensor(node, 1);
    TfLiteTensor *o = mc->AllocateTempOutputTensor(node, 0);
    if (a && b && o && a->type == kTfLiteInt8 && b->type == kTfLiteInt8 && o->type == kTfLiteInt8) {
        TfLiteTensor *var = nullptr, *cst = nullptr;
        if (IsConstantTensor(b) && NumElements(b) == 1) { var = a; cst = b; d->var_input = 0; }
        else if (IsConstantTensor(a) && NumElements(a) == 1) { var = b; cst = a; d->var_input = 1; }
        if (var && NumElements(var) == NumElements(o)) {
            const int8_t c = cst->data.int8[0];
            for (int i = 0; i < 256; i++) {
                int8_t v = (int8_t)(i - 128);
                d->lut[(uint8_t)v] = v > c ? v : c;
            }
            d->use_lut = true;
        }
    }
    if (a) mc->DeallocateTempTfLiteTensor(a);
    if (b) mc->DeallocateTempTfLiteTensor(b);
    if (o) mc->DeallocateTempTfLiteTensor(o);
    if (CapOp *c = cap_new(context, node, CapOp::MAXIMUM)) {
        if (d->use_lut && d->var_input == 0) c->lut = d->lut;
        else c->type = CapOp::UNSUPPORTED;
    }
    return kTfLiteOk;
}

TfLiteStatus MaxEval(TfLiteContext *context, TfLiteNode *node)
{
    auto *d = static_cast<MaxLutData *>(node->user_data);
    if (!d->use_lut) return g_max_orig.invoke(context, node);   /* stock kernel needs no user_data */
    const TfLiteEvalTensor *in = micro::GetEvalInput(context, node, d->var_input);
    TfLiteEvalTensor *out = micro::GetEvalOutput(context, node, 0);
    const uint8_t *src = reinterpret_cast<const uint8_t *>(micro::GetTensorData<int8_t>(in));
    int8_t *dst = micro::GetTensorData<int8_t>(out);
    const int64_t n = micro::NumElements(in);
    const int8_t *lut = d->lut;
    for (int64_t i = 0; i < n; i++) dst[i] = lut[src[i]];
    return kTfLiteOk;
}

/* ---------------------------------------------------------------- capture-only wrappers */
TFLMRegistration g_conv_orig, g_pad_orig, g_pool_orig;

TfLiteStatus ConvPrepareCap(TfLiteContext *context, TfLiteNode *node)
{
    TF_LITE_ENSURE_OK(context, g_conv_orig.prepare(context, node));
    CapOp *c = cap_new(context, node, CapOp::CONV);
    if (!c || c->type != CapOp::CONV) return kTfLiteOk;
    /* esp-nn conv.cc: user_data = struct NodeData { OpDataConv op_data; int buffer_idx; } */
    const OpDataConv *od = static_cast<const OpDataConv *>(node->user_data);
    const auto *p = static_cast<const TfLiteConvParams *>(node->builtin_data);
    MicroContext *mc = GetMicroContext(context);
    TfLiteTensor *f = mc->AllocateTempInputTensor(node, 1);
    TfLiteTensor *b = node->inputs->size > 2 ? mc->AllocateTempInputTensor(node, 2) : nullptr;
    if (f && f->type == kTfLiteInt8 && IsConstantTensor(f) && f->dims->size == 4 &&
        (!b || (b->type == kTfLiteInt32 && IsConstantTensor(b))) && p->activation == kTfLiteActNone) {
        c->filter = f->data.int8;
        c->bias = b ? b->data.i32 : nullptr;
        c->kh = f->dims->data[1];
        c->kw = f->dims->data[2];
        if (f->dims->data[0] != c->out_c || f->dims->data[3] != c->in_c) c->type = CapOp::UNSUPPORTED;
        c->stride_h = p->stride_height; c->stride_w = p->stride_width;
        c->dil_h = p->dilation_height_factor; c->dil_w = p->dilation_width_factor;
        c->pad_h = od->padding.height; c->pad_w = od->padding.width;
        c->in_zp = od->input_zero_point; c->out_zp = od->output_zero_point;
        c->act_min = od->output_activation_min; c->act_max = od->output_activation_max;
        c->mult = od->per_channel_output_multiplier;
        c->shift = od->per_channel_output_shift;
    } else {
        c->type = CapOp::UNSUPPORTED;
    }
    if (f) mc->DeallocateTempTfLiteTensor(f);
    if (b) mc->DeallocateTempTfLiteTensor(b);
    return kTfLiteOk;
}

TfLiteStatus PadPrepareCap(TfLiteContext *context, TfLiteNode *node)
{
    TF_LITE_ENSURE_OK(context, g_pad_orig.prepare(context, node));
    CapOp *c = cap_new(context, node, CapOp::PAD);
    if (!c || c->type != CapOp::PAD) return kTfLiteOk;
    MicroContext *mc = GetMicroContext(context);
    TfLiteTensor *pd = mc->AllocateTempInputTensor(node, 1);
    TfLiteTensor *cv = node->inputs->size > 2 ? mc->AllocateTempInputTensor(node, 2) : nullptr;
    if (pd && pd->type == kTfLiteInt32 && IsConstantTensor(pd) && NumElements(pd) == 8) {
        const int32_t *v = pd->data.i32;   /* [[n0,n1],[h0,h1],[w0,w1],[c0,c1]] */
        if (v[0] || v[1] || v[6] || v[7]) c->type = CapOp::UNSUPPORTED;
        c->pad_t = v[2]; c->pad_b = v[3]; c->pad_l = v[4]; c->pad_r = v[5];
        c->pad_value = (int8_t)c->out_zp;                 /* TFLM: pad with output zero point */
        if (cv) {
            if (cv->type == kTfLiteInt8 && IsConstantTensor(cv)) c->pad_value = cv->data.int8[0];
            else c->type = CapOp::UNSUPPORTED;
        }
    } else {
        c->type = CapOp::UNSUPPORTED;
    }
    if (pd) mc->DeallocateTempTfLiteTensor(pd);
    if (cv) mc->DeallocateTempTfLiteTensor(cv);
    return kTfLiteOk;
}

TfLiteStatus PoolPrepareCap(TfLiteContext *context, TfLiteNode *node)
{
    TF_LITE_ENSURE_OK(context, g_pool_orig.prepare(context, node));
    CapOp *c = cap_new(context, node, CapOp::POOL);
    if (!c || c->type != CapOp::POOL) return kTfLiteOk;
    const auto *p = static_cast<const TfLitePoolParams *>(node->builtin_data);
    c->ph = p->filter_height; c->pw = p->filter_width;
    c->psh = p->stride_height; c->psw = p->stride_width;
    c->act_min = -128; c->act_max = 127;
    /* SAME padding adds nothing when the input divides evenly by the pool
     * (stride == size, checked by the engine), so it is identical to VALID. */
    const bool same_ok = p->padding == kTfLitePaddingSame && p->stride_height == p->filter_height &&
                         p->stride_width == p->filter_width && c->in_h % p->filter_height == 0 &&
                         c->in_w % p->filter_width == 0;
    if (p->activation != kTfLiteActNone || (p->padding != kTfLitePaddingValid && !same_ok))
        c->type = CapOp::UNSUPPORTED;
    return kTfLiteOk;
}

}  // namespace

TFLMRegistration Register_CONV_2D_CAP()
{
    g_conv_orig = micro::Register_CONV_2D();
    TFLMRegistration r = g_conv_orig;
    r.prepare = ConvPrepareCap;
    return r;
}

TFLMRegistration Register_PAD_CAP()
{
    g_pad_orig = micro::Register_PAD();
    TFLMRegistration r = g_pad_orig;
    r.prepare = PadPrepareCap;
    return r;
}

TFLMRegistration Register_MAX_POOL_2D_CAP()
{
    g_pool_orig = micro::Register_MAX_POOL_2D();
    TFLMRegistration r = g_pool_orig;
    r.prepare = PoolPrepareCap;
    return r;
}

TFLMRegistration Register_LEAKY_RELU_LUT()
{
    g_leaky_orig = micro::Register_LEAKY_RELU();
    TFLMRegistration r = g_leaky_orig;
    r.init = LeakyInit;
    r.prepare = LeakyPrepare;
    r.invoke = LeakyEval;
    return r;
}

TFLMRegistration Register_MAXIMUM_LUT()
{
    g_max_orig = micro::Register_MAXIMUM();
    TFLMRegistration r = g_max_orig;
    r.init = MaxInit;
    r.prepare = MaxPrepare;
    r.invoke = MaxEval;
    return r;
}

}  // namespace tflite
