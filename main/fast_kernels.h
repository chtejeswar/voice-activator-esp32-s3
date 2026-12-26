#pragma once
#include <stdint.h>
#include "tensorflow/lite/micro/micro_common.h"

/* Parameters of one prepared operator, recorded from TFLM's own Prepare()
 * (per-channel multipliers, zero points, LUTs...). Used by the streaming
 * embedding engine so it computes exactly what TFLM computes. */
struct CapOp {
    enum Type { PAD, CONV, LEAKY, MAXIMUM, POOL, UNSUPPORTED } type;
    int in_h, in_w, in_c, out_h, out_w, out_c;     /* full-model tensor shapes (NHWC, N=1) */
    /* PAD */
    int pad_t, pad_b, pad_l, pad_r;
    int8_t pad_value;
    /* CONV */
    const int8_t *filter;                          /* [out_c][kh][kw][in_c], in flash */
    const int32_t *bias;
    int kh, kw, stride_h, stride_w, pad_h, pad_w, dil_h, dil_w;
    int32_t in_zp, out_zp, act_min, act_max;
    const int32_t *mult, *shift;                   /* per output channel (in the TFLM arena) */
    /* LEAKY / MAXIMUM */
    const int8_t *lut;                             /* 256 entries, index = (uint8_t)x */
    /* POOL */
    int ph, pw, psh, psw;
};

namespace tflite {
/* Bit-exact 256-entry lookup-table versions of int8 LEAKY_RELU and
 * MAXIMUM(x, scalar const). Other types/shapes use the stock kernels. */
TFLMRegistration Register_LEAKY_RELU_LUT();
TFLMRegistration Register_MAXIMUM_LUT();
/* Stock kernels + parameter capture. */
TFLMRegistration Register_CONV_2D_CAP();
TFLMRegistration Register_PAD_CAP();
TFLMRegistration Register_MAX_POOL_2D_CAP();
}  // namespace tflite

/* Capture control: while enabled, every Prepare() appends one CapOp.
 * fast_capture_restart() is called before each AllocateTensors(). */
void fast_capture_enable(CapOp *ops, int max_ops);
void fast_capture_restart(void);
int  fast_capture_disable(void);      /* returns number of ops recorded, -1 on overflow */
