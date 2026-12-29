#ifndef HOPE_MODEL_H
#define HOPE_MODEL_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include "hope/common.h"
#include "hope/quant.h"
#include "hope/rtrl.h"
#include "hope/delta.h"
#include "hope/pkm.h"
#include "hope/hippocampus.h"
#include "hope/bpe.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Hope Unified Language Engine (hope_core v0.6)
 *   Token Embedding E[V, D]
 *   -> L Stacked Exact Forward RTRL Blocks (L = 1..HOPE_MAX_LAYERS, optional Conv1D k=4 & n_groups)
 *      - Legacy untied mode (tie_embeddings=false): Layer L-1 projects D -> V directly
 *      - v0.6 Weight-Tied mode (tie_embeddings=true): All L layers D -> D (RMSNorm + Residual),
 *        final RMSNorm(x_L) @ E^T -> smooth soft-cap 7.0*tanh(y/7.0) -> y_core[V]
 *   + Always-On 65K RFF-NLMS Sparse-Row PKM (K=8, D_q=64, <=32 nnz/row) -> y_pkm[V]
 *   Unified output: y_total = y_core + y_pkm, probs = softmax(y_total)
 *
 * ZERO Transformer, ZERO BPTT, ZERO activation history, ZERO mode switches.
 */

#define HOPE_MAX_LAYERS 40

typedef struct {
    int   vocab_size;     /* e.g. 384 (Gate 3), 4096 (v0.5), 16384 (v0.6), 49152 (v0.8 SmolLM2) */
    int   d_model;        /* e.g. 64, 256, 384, 512, 576, 960 */
    int   h_dim;          /* complex channels H (RTRL mode) */
    int   d_ff;           /* SwiGLU hidden dim */
    int   n_layers;       /* 1..HOPE_MAX_LAYERS (0 defaults to 2) */
    int   n_groups;       /* 1 = dense RTRL, >1 = grouped exact RTRL (0 defaults to 1) */
    int   conv_k;         /* 0 = disabled, 4 = short causal depthwise Conv1D */
    bool  tie_embeddings; /* true = uniform D->D layers + final RMSNorm + tied E^T head */
    float pkm_tau;        /* 0.05f */
    float pkm_clip;       /* 12.0f */
    float pkm_lr;         /* Unified NLMS PKM learning rate */
    float pkm_active_wd;  /* Active-slot-only weight decay */
    uint64_t seed;

    /* v0.8 Core v3 fields (HOPECOR7: 0% Attention Gated Delta-Rule + Decoupled SwiGLU) */
    bool  is_delta;       /* false = legacy RTRL/RG-LRU (HOPECOR4/6); true = Delta/Hybrid (HOPECOR7/8) */
    int   n_heads;        /* Number of query heads (e.g. 9 for 135M, 16 for Qwen3-1.7B) */
    int   head_dim;       /* Head dim (d_model / n_heads, e.g. 64 or 128) */
    float rms_eps;        /* RMSNorm epsilon (1e-6f for Qwen3, 1e-5f for SmolLM2) */
    float softcap;        /* 7.0f in legacy RTRL; 0.0f = unbounded logits (KL distillation) */

    /* v0.9 Core v4 fields (HOPECOR8: 3:1 Hybrid GQA Delta-Rule + O(1) Ring-Buffer SWA) */
    int   n_kv_heads;     /* 0 defaults to n_heads; e.g. 8 for Qwen3-1.7B (H_q=16, H_kv=8) */
    int   swa_window;     /* 0 = disabled; e.g. 256 for fixed O(1) ring-buffer SWA */
    int   swa_every;      /* 0 = all Delta; e.g. 4 = layers 3,7,11,15,19,23,27 are SWA */
    float rope_theta;     /* 0 defaults to 1000000.0f (Qwen3 RoPE base) */
} HopeConfig;

typedef struct {
    HopeConfig   cfg;
    BpeTokenizer bpe;

    float    *E;                       /* [vocab_size * d_model] FP32 embeddings (NULL if Q8_0/Q4_0) */
    bool      has_q8;
    Q8Matrix  qE;                      /* Optional Q8_0 quantized E (for low-RAM CPU inference) */
    bool      has_q4;
    Q4Matrix  q4E;                     /* Optional Q4_0 quantized E (4.5 bits/weight) */
    float    *final_rms;               /* [d_model] final RMSNorm scale when tie_embeddings=true */

    int        n_layers;
    RtrlLayer  layers[HOPE_MAX_LAYERS];  /* Used when !cfg.is_delta */
    DeltaLayer dlayers[HOPE_MAX_LAYERS]; /* Used when  cfg.is_delta */

    /* Fixed orthonormal RFF projection [PKM_Q_DIM x proj_in_dim] + phase [PKM_Q_DIM] */
    float    *P_proj;
    float     P_phase[PKM_Q_DIM];
    int       proj_in_dim;

    PkmMemory       pkm;
    HopeHippocampus hippo;
} HopeModel;

typedef struct {
    int        n_layers;
    bool       is_delta;
    RtrlState  layers[HOPE_MAX_LAYERS];
    DeltaState dlayers[HOPE_MAX_LAYERS];
    uint32_t  prev_tok;
    bool      has_prev;
    float    *h_buf[HOPE_MAX_LAYERS];  /* Intermediate hidden activations [d_model] */
    float    *h_final;                 /* [d_model] RMSNorm(x_L) when tie_embeddings=true */
    float     inv_rms_final;
    float    *e_cur_buf;               /* [d_model] dequantized E[tok] scratch for Q8_0 */
    float    *e_prev_buf;              /* [d_model] dequantized E[prev_tok] scratch for Q8_0 */
    float    *q_in;                    /* [proj_in_dim] */
    float     q64[PKM_Q_DIM];
    float    *y_core;                  /* [vocab_size] */
    float    *y_pkm;                   /* [vocab_size] */
    float    *y_total;                 /* [vocab_size] */
    float    *probs;                   /* [vocab_size] */
    float    *tmp_v1;                  /* [vocab_size] heap scratch (safe for V=16K/32K) */
    float    *tmp_v2;                  /* [vocab_size] heap scratch (safe for V=16K/32K) */
    PkmLookup pkm_lookup;
} HopeState;

typedef struct {
    float   *gE;                       /* [vocab_size * d_model] */
    size_t   nE;
    float   *g_final_rms;              /* [d_model] when tie_embeddings=true */
    int      d_model;
    int      n_layers;
    RtrlGrad layers[HOPE_MAX_LAYERS];
} HopeGrad;

typedef struct {
    float   *mE, *vE;
    float   *m_final_rms, *v_final_rms;
    int      n_layers;
    float   *mL[HOPE_MAX_LAYERS];
    float   *vL[HOPE_MAX_LAYERS];
    uint64_t step;
} HopeOpt;

int    hope_model_init(HopeModel *m, const HopeConfig *cfg);
void   hope_model_free(HopeModel *m);
size_t hope_model_core_params(const HopeModel *m);

/* Convert Core bulk matrices (E + SwiGLU/Delta) to Gate-Safe Q8_0 INT8 or Q4_0 4-bit in-place */
int    hope_model_quantize_q8(HopeModel *m);
int    hope_model_quantize_q4(HopeModel *m);

int  hope_state_init(HopeState *st, const HopeModel *m);
void hope_state_reset(HopeState *st);
void hope_state_free(HopeState *st);

int  hope_grad_init(HopeGrad *g, const HopeModel *m);
void hope_grad_zero(HopeGrad *g);
void hope_grad_accum(HopeGrad *dst, const HopeGrad *src);
bool hope_grad_has_nan(const HopeGrad *g);
void hope_grad_free(HopeGrad *g);

int  hope_opt_init(HopeOpt *opt, const HopeModel *m);
void hope_opt_free(HopeOpt *opt);

/* Unified forward step: computes y_core, y_pkm, y_total = y_core + y_pkm, probs */
void hope_forward_step(const HopeModel *m, HopeState *st,
                       uint32_t tok, bool track_traces);

/* Instantaneous step-t core backward (ZERO BPTT) into `g` with optional label smoothing */
void hope_backward_step(const HopeModel *m, const HopeState *st,
                        uint16_t tok, uint16_t target_tok, float grad_scale,
                        float label_smooth, HopeGrad *g);

/* Sparse PKM update on active K=8 slots only (ZERO decay on inactive slots) */
void hope_pkm_update(HopeModel *m, const HopeState *st, uint16_t target_tok);

/* Apply AdamW update to E, optional final_rms, and all RTRL layers */
void hope_adamw_step(HopeModel *m, const HopeGrad *g,
                     HopeOpt *opt, float lr_core, float wd, float grad_clip);

/* Evaluate unified_ppl, unified_acc, core_only_ppl, core_only_acc on token stream */
void hope_eval_stream(const HopeModel *m, const uint16_t *tokens, size_t n_tokens,
                      double *unified_ppl, double *unified_acc,
                      double *core_ppl, double *core_acc, int *nans_out);

/* Live zero-replay streaming update (supports both FP32 Core+PKM and Q8_0 PKM-only) */
void hope_live_learn_stream(HopeModel *m, HopeState *st,
                            HopeGrad *g, HopeOpt *opt,
                            const uint16_t *tokens, size_t n_tokens, float lr_core);

/* Autoregressive generation (supports V > 65,535 via uint32_t IDs + u16 wrappers) */
size_t hope_generate_u32(const HopeModel *m, HopeState *st,
                         const uint32_t *prompt_ids, size_t prompt_len,
                         uint32_t *gen_ids, size_t max_new_tokens,
                         float temperature, float top_p, float rep_penalty,
                         HopeRng *rng);

size_t hope_generate_ex(const HopeModel *m, HopeState *st,
                        const uint16_t *prompt_ids, size_t prompt_len,
                        uint16_t *gen_ids, size_t max_new_tokens,
                        float temperature, float top_p, float rep_penalty,
                        HopeRng *rng);

size_t hope_generate(const HopeModel *m, HopeState *st,
                     const uint16_t *prompt_ids, size_t prompt_len,
                     uint16_t *gen_ids, size_t max_new_tokens,
                     float temperature, HopeRng *rng);

/*
 * Pathway B (Native Zero-Dependency Semantic Episodic Memory):
 *   - hope_encode_hippo_key_u32 / hope_encode_hippo_key: fast partial-layer forward
 *     (layers 0..mid_layer only, no output head!) -> [mean(E); mean(h_mid); last(h_mid)] -> 64D key.
 *   - hope_hippo_learn_text: stores/revises compact BPE episode in m->hippo (zero replay).
 *   - hope_hippo_format_prompt: queries m->hippo via exact SSE2 cosine scan.
 */
void hope_encode_hippo_key_u32(const HopeModel *m, HopeState *st,
                               const uint32_t *toks, size_t n_toks, float *key64_out);
void hope_encode_hippo_key(const HopeModel *m, HopeState *st,
                           const uint16_t *toks, size_t n_toks, float *key64_out);
int  hope_hippo_learn_text(HopeModel *m, HopeState *st, const char *text, bool *was_overwrite_out);
/* Auto-capture persistent facts during natural chat (returns episode idx >= 0 if stored, -1 if skipped) */
int  hope_hippo_maybe_auto_learn(HopeModel *m, HopeState *st, const char *text,
                                 bool *was_overwrite_out, float *prob_out);
int  hope_hippo_format_prompt(const HopeModel *m, HopeState *st,
                              const char *user_msg, char *prompt_out, size_t prompt_cap);
int  hope_hippo_format_prompt_ex(const HopeModel *m, HopeState *st,
                                 const char *user_msg, bool is_continuation,
                                 char *prompt_out, size_t prompt_cap);

/* Checkpoint save/load: writes HOPECOR6/7 (FP32, Q8_0, or Q4_0, optional Hippocampus), loads v4/v6/v7 */
int  hope_model_save(const HopeModel *m, const char *path);
int  hope_model_load(HopeModel *m, const char *path);

#ifdef __cplusplus
}
#endif

#endif /* HOPE_MODEL_H */
