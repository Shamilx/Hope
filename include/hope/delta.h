#ifndef HOPE_DELTA_H
#define HOPE_DELTA_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>
#include "hope/common.h"
#include "hope/quant.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Pillar 1 v4: HOPECOR8 Hybrid O(1)-RAM Block (HOPE v0.9 / v1.0)
 *
 * Supports two strictly O(1)-RAM mixer modes per layer (same decoupled SwiGLU):
 *
 *   Mode A (!is_swa) — Grouped-Query Gated Delta-Rule (O(1) Associative Matrix State):
 *     u         = RMSNorm(x, rms1_w, eps)
 *     q         = SiLU(CausalConv1D_k4(W_q u))            [n_heads * head_dim]
 *     k, v      = SiLU(CausalConv1D_k4(W_k u, W_v u))     [n_kv_heads * head_dim]
 *     q_h, k_kh = L2Norm(q_h), L2Norm(k_kh)
 *     g_kh      = sigmoid(b_g[kh]    + W_g[kh]    . u)    (scalar decay in (0,1), FP32)
 *     beta_kh   = sigmoid(b_beta[kh] + W_beta[kh] . u)    (scalar write in (0,1), FP32)
 *     S_dec     = g_kh * S_{t-1,kh}
 *     S_{t,kh}  = S_dec + beta_kh * (v_kh - S_dec @ k_kh) @ k_kh^T
 *     o_h       = RMSNorm(S_{t,kh} @ q_h, o_norm_w, eps)  (kh = h / (n_heads / n_kv_heads))
 *     x_mid     = x + W_o @ concat(o_h)
 *
 *   Mode B (is_swa) — Exact O(1) Ring-Buffer Sliding-Window Attention (W = swa_window):
 *     u         = RMSNorm(x, rms1_w, eps)
 *     q, k, v   = W_q u, W_k u, W_v u                     (no conv/SiLU; exact Qwen3 match)
 *     q_h       = RoPE(RMSNorm(q_h, q_norm_w, eps), pos, rope_theta)
 *     k_kh      = RoPE(RMSNorm(k_kh, k_norm_w, eps), pos, rope_theta)
 *     write (k, v) into fixed-size W-slot ring buffer (ZERO RAM growth past W tokens!)
 *     o_h       = Softmax(q_h . K_ring[kh] / sqrt(dh)) @ V_ring[kh]
 *     x_mid     = x + W_o @ concat(o_h)
 *
 *   Sub-block 2 (Decoupled SwiGLU — exact Qwen3 / Llama / SmolLM2 shape):
 *     u2        = RMSNorm(x_mid, rms2_w, eps)
 *     s         = SiLU(W_gate u2) * (W_up u2)
 *     x_out     = x_mid + W_down s
 */

#define DELTA_CONV_K 4

typedef struct {
    int   d_model;
    int   d_ff;
    int   n_heads;
    int   n_kv_heads; /* <= n_heads; divides n_heads (kv_dim = n_kv_heads * head_dim) */
    int   head_dim;   /* d_model == n_heads * head_dim */
    int   conv_k;     /* 4 for Delta layers */
    float rms_eps;    /* 1e-6f for Qwen3, 1e-5f for SmolLM2 */

    /* Hybrid O(1) Sliding-Window Attention parameters */
    bool  is_swa;     /* false = GQA Gated Delta-Rule, true = O(1) Ring-Buffer SWA */
    int   swa_window; /* Ring-buffer capacity W (e.g. 256) when is_swa=true */
    float rope_theta; /* RoPE base frequency (e.g. 1000000.0f for Qwen3) */

    /* FP32 normalization, gates, and short conv (always FP32 even under Q8_0/Q4_0!) */
    float *rms1_w;    /* [d_model] */
    float *rms2_w;    /* [d_model] */

    /* Delta-Rule specific FP32 params (NULL when is_swa=true) */
    float *o_norm_w;  /* [head_dim] per-head output RMSNorm */
    float *conv_q_w;  /* [d_model * conv_k] */
    float *conv_k_w;  /* [kv_dim  * conv_k] */
    float *conv_v_w;  /* [kv_dim  * conv_k] */
    float *W_g;       /* [n_kv_heads * d_model] */
    float *b_g;       /* [n_kv_heads] */
    float *W_beta;    /* [n_kv_heads * d_model] */
    float *b_beta;    /* [n_kv_heads] */

    /* SWA specific FP32 QK-Norm params (NULL when is_swa=false) */
    float *q_norm_w;  /* [head_dim] Qwen3 per-head Q RMSNorm (before RoPE) */
    float *k_norm_w;  /* [head_dim] Qwen3 per-head K RMSNorm (before RoPE) */

    /* Bulk linear matrices (FP32 when !has_q8 && !has_q4; NULL otherwise) */
    float *W_q;       /* [d_model * d_model] */
    float *W_k;       /* [kv_dim  * d_model] */
    float *W_v;       /* [kv_dim  * d_model] */
    float *W_o;       /* [d_model * d_model] */
    float *W_gate;    /* [d_ff    * d_model] */
    float *W_up;      /* [d_ff    * d_model] */
    float *W_down;    /* [d_model * d_ff] */

    /* Optional gate-safe Q8_0 or Q4_0 quantized bulk matrices (mutually exclusive) */
    bool     has_q8;
    Q8Matrix qW_q;
    Q8Matrix qW_k;
    Q8Matrix qW_v;
    Q8Matrix qW_o;
    Q8Matrix qW_gate;
    Q8Matrix qW_up;
    Q8Matrix qW_down;

    bool     has_q4;
    Q4Matrix q4W_q;
    Q4Matrix q4W_k;
    Q4Matrix q4W_v;
    Q4Matrix q4W_o;
    Q4Matrix q4W_gate;
    Q4Matrix q4W_up;
    Q4Matrix q4W_down;
} DeltaLayer;

typedef struct {
    int    d_model;
    int    d_ff;
    int    n_heads;
    int    n_kv_heads;
    int    head_dim;
    int    conv_k;
    bool   is_swa;
    int    swa_window;

    /* Mode A (!is_swa): Strictly O(1) persistent recurrent state */
    float *S;         /* [n_kv_heads * head_dim * head_dim] associative matrix state */
    float *cq_hist;   /* [(conv_k - 1) * d_model] */
    float *ck_hist;   /* [(conv_k - 1) * kv_dim] */
    float *cv_hist;   /* [(conv_k - 1) * kv_dim] */

    /* Mode B (is_swa): Strictly O(1) fixed-size W-slot ring buffer */
    float   *k_ring;  /* [swa_window * kv_dim] */
    float   *v_ring;  /* [swa_window * kv_dim] */
    float   *scores;  /* [swa_window] attention score scratch */
    int      ring_pos;
    int      ring_len;
    uint64_t step_pos;

    /* Per-step scratch buffers (heap-allocated once) */
    float *u;         /* [d_model] */
    float *q;         /* [d_model] */
    float *k;         /* [kv_dim] */
    float *v;         /* [kv_dim] */
    float *o;         /* [d_model] */
    float *x_mid;     /* [d_model] */
    float *a;         /* [d_ff] */
    float *b;         /* [d_ff] */
    int16_t    *xq16; /* [max(d_model, d_ff)] */
    Q8ActBlock *xb;   /* [(max(d_model, d_ff) + 31) / 32] */
} DeltaState;

/* Extended initializer supporting GQA Delta-Rule and O(1) Ring-Buffer SWA */
int    delta_layer_init_ex(DeltaLayer *l, int d_model, int d_ff,
                           int n_heads, int n_kv_heads, int conv_k, float rms_eps,
                           bool is_swa, int swa_window, float rope_theta,
                           bool for_q8_load, HopeRng *rng);

/* Backward-compatible v0.8 initializer (is_swa=false, n_kv_heads=n_heads) */
int    delta_layer_init(DeltaLayer *l, int d_model, int d_ff, int n_heads,
                        int conv_k, float rms_eps, bool for_q8_load, HopeRng *rng);
void   delta_layer_free(DeltaLayer *l);
size_t delta_layer_num_params(const DeltaLayer *l);
int    delta_layer_quantize_q8(DeltaLayer *l);
int    delta_layer_quantize_q4(DeltaLayer *l);

int  delta_state_init(DeltaState *st, const DeltaLayer *l);
void delta_state_reset(DeltaState *st);
void delta_state_free(DeltaState *st);

/* Single-token O(1) forward pass (pure C11 + SIMD, supports FP32, Q8_0, and Q4_0) */
void delta_layer_forward(const DeltaLayer *l, DeltaState *st,
                         const float *x_in, float *y_out);

/* Serialization: is_v8=false for legacy HOPECOR7, is_v8=true for HOPECOR8 hybrid */
int  delta_layer_save_ex(const DeltaLayer *l, FILE *fp, bool is_v8);
int  delta_layer_save(const DeltaLayer *l, FILE *fp);
int  delta_layer_load_v8(DeltaLayer *l, FILE *fp, int quant_mode, bool is_v8);
int  delta_layer_load_ex(DeltaLayer *l, FILE *fp, int quant_mode);
int  delta_layer_load(DeltaLayer *l, FILE *fp, bool is_q8);

#ifdef __cplusplus
}
#endif

#endif /* HOPE_DELTA_H */
