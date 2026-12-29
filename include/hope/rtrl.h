#ifndef HOPE_RTRL_H
#define HOPE_RTRL_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include "hope/common.h"
#include "hope/quant.h"

#ifdef __cplusplus
extern "C" {
#endif

#define HOPE_MAX_CONV_K 4

/*
 * Pillar 1: Exact Forward RTRL Diagonal Complex Block
 *
 * Recurrence (per channel k = 0..H-1, input x_t in R^D):
 *   g     = sigmoid(b_g[k] + dot(W_g[k], x_t))
 *   i_t   = sigmoid(b_i[k] + dot(W_i[k], x_t))
 *   w     = b_w[k] + dot(W_w[k], x_t),  phi = (1 - g) * w
 *   lam   = g * exp(i * phi),           p = exp(i * phi) * z_{t-1}
 *   gamma = sqrt(max(1e-12, (1 - g) * (1 + g)))
 *   u     = (b_re[k] + dot(U_re[k], x_t)) + i * (b_im[k] + dot(U_im[k], x_t))
 *   z_t   = g * p + gamma * i_t * u
 *
 * Readout (D_h = 2*H):
 *   h       = [tanh(z_re); tanh(z_im)]
 *   s       = silu(W_a * h + b_a) * (W_b * h + b_b)
 *   y_layer = W_out * s + W_skip * h + b_out (+ x_t if use_residual && D_out == D_in)
 *
 * ZERO BPTT, ZERO activation history storage.
 */

typedef struct {
    int d_in;
    int h_dim;       /* Number of complex channels H (D_h = 2*H) */
    int d_ff;        /* SwiGLU hidden size */
    int d_out;       /* Output dimension */
    int n_groups;    /* Input groups for grouped exact RTRL (0 or 1 = dense, >1 divides d_in & h_dim) */
    int conv_k;      /* Short causal depthwise Conv1D width (0 = disabled, 1..4 = enabled) */
    float g_min;     /* Init gate g range lower bound (e.g. 0.50f) */
    float g_max;     /* Init gate g range upper bound (e.g. 0.995f) */
    float b_i_init;  /* Initial write-gate bias (e.g. -1.0f) */
    bool use_rmsnorm;
    bool use_residual;
} RtrlLayerConfig;

typedef struct {
    RtrlLayerConfig cfg;

    /* Optional input RMSNorm scale [d_in] */
    float *rms_scale;

    /* Optional short causal depthwise Conv1D [d_in * conv_k] + bias [d_in] */
    float *W_conv, *b_conv;

    /* Complex recurrence weights: each [h_dim * d_grp] and bias [h_dim] */
    float *W_g,  *b_g;
    float *W_i,  *b_i;
    float *W_w,  *b_w;
    float *U_re, *b_re;
    float *U_im, *b_im;

    /* SwiGLU + linear skip readout (D_h = 2 * h_dim); NULL if quantized to Q8_0 */
    float *W_a,    *b_a;     /* [d_ff * D_h], [d_ff] */
    float *W_b,    *b_b;     /* [d_ff * D_h], [d_ff] */
    float *W_out,  *b_out;   /* [d_out * d_ff], [d_out] */
    float *W_skip;           /* [d_out * D_h] */

    /* Contiguous flat buffer owning FP32 parameters */
    float *param_buf;
    size_t num_params;

    /* Optional gate-safe Q8_0 or Q4_0 quantized readout matrices (mutually exclusive; gates stay FP32) */
    bool     has_q8;
    Q8Matrix qW_a, qW_b, qW_out, qW_skip;
    bool     has_q4;
    Q4Matrix q4W_a, q4W_b, q4W_out, q4W_skip;
} RtrlLayer;

/* Thread-private per-sequence state & exact forward sensitivity traces (O(H*D)) */
typedef struct {
    int d_in;
    int d_grp;       /* d_in / n_groups */
    int conv_k;      /* 0 or 1..4 */
    int h_dim;
    int d_ff;
    int d_out;

    /* Current complex state z_t [h_dim] */
    float *z_re, *z_im;

    /* Optional causal Conv1D shift buffer [conv_k * d_in] and output [d_in] */
    float *conv_hist;
    float *x_conv;

    /* Exact forward traces for weight matrices [h_dim * d_in] (real + imag) */
    float *eg_re, *eg_im;
    float *ei_re, *ei_im;
    float *ew_re, *ew_im;
    float *eu_re, *eu_im;   /* Shared by U_re and U_im (U_im uses i * eu) */

    /* Exact forward traces for biases [h_dim] (real + imag) */
    float *ebg_re, *ebg_im;
    float *ebi_re, *ebi_im;
    float *ebw_re, *ebw_im;
    float *ebu_re, *ebu_im;

    /* Same-timestep scratch for readout & instantaneous spatial Jacobian (ZERO history) */
    float *x_raw;
    float *x_norm;
    float  inv_rms;
    float *g_t, *i_t, *w_t;
    float *imm_g_re, *imm_g_im;
    float *imm_i_re, *imm_i_im;
    float *imm_w_re, *imm_w_im;
    float *imm_u_re;
    float *h_t;              /* [2*h_dim] */
    float *a_t, *b_t, *s_t;  /* [d_ff] */
    float *y_t;              /* [d_out] */
} RtrlState;

typedef struct {
    float *grad_buf;
    size_t num_params;
} RtrlGrad;

/* Layer lifecycle */
int  rtrl_layer_init(RtrlLayer *layer, const RtrlLayerConfig *cfg, HopeRng *rng);
void rtrl_layer_free(RtrlLayer *layer);

/* Gate-safe Q8_0 / Q4_0 quantization: quantizes W_a/W_b/W_out/W_skip and compacts FP32 param_buf */
int  rtrl_layer_quantize_q8(RtrlLayer *layer);
int  rtrl_layer_save_q8(const RtrlLayer *layer, FILE *fp);
int  rtrl_layer_load_q8(RtrlLayer *layer, FILE *fp);

int  rtrl_layer_quantize_q4(RtrlLayer *layer);
int  rtrl_layer_save_q4(const RtrlLayer *layer, FILE *fp);
int  rtrl_layer_load_q4(RtrlLayer *layer, FILE *fp);

/* State & gradient buffer lifecycle */
int  rtrl_state_init(RtrlState *st, const RtrlLayerConfig *cfg);
void rtrl_state_reset(RtrlState *st);
void rtrl_state_free(RtrlState *st);

int  rtrl_grad_init(RtrlGrad *grad, const RtrlLayer *layer);
void rtrl_grad_zero(RtrlGrad *grad);
void rtrl_grad_accum(RtrlGrad *dst, const RtrlGrad *src);
void rtrl_grad_free(RtrlGrad *grad);

/*
 * Forward step: updates z_t and exact forward sensitivity traces in-place.
 * If track_traces == false (pure inference), skips O(H*D) trace updates.
 */
void rtrl_layer_forward(const RtrlLayer *layer, RtrlState *st,
                        const float *x_in, float *y_out, bool track_traces);

/*
 * Instantaneous step-t credit assignment (ZERO BPTT):
 *   - Uses st's current forward traces to accumulate temporal gradients into `grad`.
 *   - If dx_in != NULL, computes exact instantaneous spatial Jacobian dx_t = (dy_t / dx_t)^T * dy_out.
 */
void rtrl_layer_backward_step(const RtrlLayer *layer, const RtrlState *st,
                              const float *dy_out, RtrlGrad *grad, float *dx_in);

/* AdamW step applying weight decay to 2D matrices only (no decay on biases/RMSNorm) */
void rtrl_layer_adamw_step(RtrlLayer *layer, const RtrlGrad *grad,
                           float *m, float *v, const HopeAdamWConfig *cfg);

#ifdef __cplusplus
}
#endif

#endif /* HOPE_RTRL_H */
