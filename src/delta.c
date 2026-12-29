#include "hope/delta.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#  define HOPE_DELTA_SSE2 1
#  include <emmintrin.h>
#else
#  define HOPE_DELTA_SSE2 0
#endif

static inline float delta_dot_f(const float *a, const float *b, int n) {
#if HOPE_DELTA_SSE2
    __m128 acc0 = _mm_setzero_ps();
    __m128 acc1 = _mm_setzero_ps();
    int i = 0;
    for (; i + 7 < n; i += 8) {
        acc0 = _mm_add_ps(acc0, _mm_mul_ps(_mm_loadu_ps(a + i),     _mm_loadu_ps(b + i)));
        acc1 = _mm_add_ps(acc1, _mm_mul_ps(_mm_loadu_ps(a + i + 4), _mm_loadu_ps(b + i + 4)));
    }
    acc0 = _mm_add_ps(acc0, acc1);
    for (; i + 3 < n; i += 4) {
        acc0 = _mm_add_ps(acc0, _mm_mul_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i)));
    }
    __m128 shuf = _mm_shuffle_ps(acc0, acc0, _MM_SHUFFLE(2, 3, 0, 1));
    acc0 = _mm_add_ps(acc0, shuf);
    shuf = _mm_movehl_ps(shuf, acc0);
    acc0 = _mm_add_ss(acc0, shuf);
    float s = _mm_cvtss_f32(acc0);
    for (; i < n; i++) s += a[i] * b[i];
    return s;
#else
    float s = 0.0f;
    for (int i = 0; i < n; i++) s += a[i] * b[i];
    return s;
#endif
}

static inline void delta_axpy_f(float *y, const float *x, float a, int n) {
#if HOPE_DELTA_SSE2
    __m128 va = _mm_set1_ps(a);
    int i = 0;
    for (; i + 7 < n; i += 8) {
        _mm_storeu_ps(y + i,     _mm_add_ps(_mm_loadu_ps(y + i),     _mm_mul_ps(va, _mm_loadu_ps(x + i))));
        _mm_storeu_ps(y + i + 4, _mm_add_ps(_mm_loadu_ps(y + i + 4), _mm_mul_ps(va, _mm_loadu_ps(x + i + 4))));
    }
    for (; i + 3 < n; i += 4) {
        _mm_storeu_ps(y + i, _mm_add_ps(_mm_loadu_ps(y + i), _mm_mul_ps(va, _mm_loadu_ps(x + i))));
    }
    for (; i < n; i++) y[i] += a * x[i];
#else
    for (int i = 0; i < n; i++) y[i] += a * x[i];
#endif
}

static void delta_matvec_fp32(const float *W, int rows, int cols,
                              const float *x, float *y, int add_to_y) {
    int r;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(rows >= 256)
#endif
    for (r = 0; r < rows; r++) {
        float v = delta_dot_f(W + (size_t)r * (size_t)cols, x, cols);
        if (add_to_y) y[r] += v;
        else          y[r]  = v;
    }
}

static void delta_rmsnorm(const float *x, const float *w, float *out, int n, float eps) {
    float ss = delta_dot_f(x, x, n);
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    for (int i = 0; i < n; i++) out[i] = x[i] * inv * w[i];
}

static inline float delta_silu_f(float x) {
    return x * hope_sigmoid_f(x);
}

/* NeoX half-split RoPE (exact match to HuggingFace Qwen3 / Llama apply_rotary_pos_emb) */
static void delta_apply_rope_neox(float *vec, int dh, uint64_t pos, float rope_theta) {
    const int half = dh / 2;
    const double dpos = (double)pos;
    const double inv_dh = 2.0 / (double)dh;
    const double log_theta = log((double)rope_theta);
    for (int i = 0; i < half; i++) {
        double freq  = exp(-log_theta * ((double)i * inv_dh));
        double angle = dpos * freq;
        float c = (float)cos(angle);
        float s = (float)sin(angle);
        float x0 = vec[i];
        float x1 = vec[i + half];
        vec[i]        = x0 * c - x1 * s;
        vec[i + half] = x1 * c + x0 * s;
    }
}

static void delta_causal_conv1d_silu(float *x, float *hist, const float *W, int D, int K) {
    if (K <= 1) {
        for (int i = 0; i < D; i++) x[i] = delta_silu_f(x[i]);
        return;
    }
    const int hm = K - 1;
    for (int i = 0; i < D; i++) {
        const float *w = W + (size_t)i * (size_t)K;
        float raw = x[i];
        float acc = w[0] * raw;
        for (int c = 1; c < K; c++) {
            acc += w[c] * hist[(size_t)(c - 1) * (size_t)D + (size_t)i];
        }
        for (int c = hm - 1; c >= 1; c--) {
            hist[(size_t)c * (size_t)D + (size_t)i] = hist[(size_t)(c - 1) * (size_t)D + (size_t)i];
        }
        hist[i] = raw;
        x[i] = delta_silu_f(acc);
    }
}

static void delta_init_mat(float *W, size_t n, float std, HopeRng *rng) {
    for (size_t i = 0; i < n; i++) W[i] = hope_rng_normal_f(rng) * std;
}

int delta_layer_init_ex(DeltaLayer *l, int d_model, int d_ff,
                        int n_heads, int n_kv_heads, int conv_k, float rms_eps,
                        bool is_swa, int swa_window, float rope_theta,
                        bool for_q8_load, HopeRng *rng) {
    memset(l, 0, sizeof(*l));
    if (n_kv_heads <= 0) n_kv_heads = n_heads;
    if (d_model <= 0 || d_ff <= 0 || n_heads <= 0 || n_kv_heads <= 0 ||
        (d_model % n_heads) != 0 || (n_heads % n_kv_heads) != 0) {
        return -1;
    }
    l->d_model    = d_model;
    l->d_ff       = d_ff;
    l->n_heads    = n_heads;
    l->n_kv_heads = n_kv_heads;
    l->head_dim   = d_model / n_heads;
    l->conv_k     = (conv_k > 0) ? conv_k : DELTA_CONV_K;
    l->rms_eps    = (rms_eps > 0.0f) ? rms_eps : 1e-5f;
    l->is_swa     = is_swa;
    l->swa_window = is_swa ? ((swa_window > 0) ? swa_window : 256) : 0;
    l->rope_theta = (rope_theta > 0.0f) ? rope_theta : 1000000.0f;

    const size_t D    = (size_t)d_model;
    const size_t DF   = (size_t)d_ff;
    const size_t Hkv  = (size_t)n_kv_heads;
    const size_t dh   = (size_t)l->head_dim;
    const size_t KV   = Hkv * dh;
    const size_t K    = (size_t)l->conv_k;

    l->rms1_w = (float *)malloc(D * sizeof(float));
    l->rms2_w = (float *)malloc(D * sizeof(float));
    if (!l->rms1_w || !l->rms2_w) {
        delta_layer_free(l);
        return -1;
    }
    for (size_t i = 0; i < D; i++) { l->rms1_w[i] = 1.0f; l->rms2_w[i] = 1.0f; }

    if (is_swa) {
        l->q_norm_w = (float *)malloc(dh * sizeof(float));
        l->k_norm_w = (float *)malloc(dh * sizeof(float));
        if (!l->q_norm_w || !l->k_norm_w) {
            delta_layer_free(l);
            return -1;
        }
        for (size_t i = 0; i < dh; i++) { l->q_norm_w[i] = 1.0f; l->k_norm_w[i] = 1.0f; }
    } else {
        l->o_norm_w = (float *)malloc(dh * sizeof(float));
        l->conv_q_w = (float *)calloc(D  * K, sizeof(float));
        l->conv_k_w = (float *)calloc(KV * K, sizeof(float));
        l->conv_v_w = (float *)calloc(KV * K, sizeof(float));
        l->W_g      = (float *)calloc(Hkv * D, sizeof(float));
        l->b_g      = (float *)calloc(Hkv, sizeof(float));
        l->W_beta   = (float *)calloc(Hkv * D, sizeof(float));
        l->b_beta   = (float *)calloc(Hkv, sizeof(float));
        if (!l->o_norm_w || !l->conv_q_w || !l->conv_k_w || !l->conv_v_w ||
            !l->W_g || !l->b_g || !l->W_beta || !l->b_beta) {
            delta_layer_free(l);
            return -1;
        }
        for (size_t i = 0; i < dh; i++) l->o_norm_w[i] = 1.0f;
        for (size_t i = 0; i < D;  i++) l->conv_q_w[i * K] = 1.0f;
        for (size_t i = 0; i < KV; i++) {
            l->conv_k_w[i * K] = 1.0f;
            l->conv_v_w[i * K] = 1.0f;
        }
        for (size_t h = 0; h < Hkv; h++) {
            l->b_g[h]    = 2.5f;
            l->b_beta[h] = 0.0f;
        }
    }

    if (!for_q8_load) {
        l->W_q    = (float *)malloc(D  * D  * sizeof(float));
        l->W_k    = (float *)malloc(KV * D  * sizeof(float));
        l->W_v    = (float *)malloc(KV * D  * sizeof(float));
        l->W_o    = (float *)malloc(D  * D  * sizeof(float));
        l->W_gate = (float *)malloc(DF * D  * sizeof(float));
        l->W_up   = (float *)malloc(DF * D  * sizeof(float));
        l->W_down = (float *)malloc(D  * DF * sizeof(float));
        if (!l->W_q || !l->W_k || !l->W_v || !l->W_o ||
            !l->W_gate || !l->W_up || !l->W_down) {
            delta_layer_free(l);
            return -1;
        }
        if (rng) {
            float s_d  = 1.0f / sqrtf((float)d_model);
            float s_df = 1.0f / sqrtf((float)d_ff);
            if (!is_swa) {
                delta_init_mat(l->W_g,    Hkv * D, 0.02f * s_d, rng);
                delta_init_mat(l->W_beta, Hkv * D, 0.02f * s_d, rng);
            }
            delta_init_mat(l->W_q,    D  * D,  s_d,  rng);
            delta_init_mat(l->W_k,    KV * D,  s_d,  rng);
            delta_init_mat(l->W_v,    KV * D,  s_d,  rng);
            delta_init_mat(l->W_o,    D  * D,  0.5f * s_d, rng);
            delta_init_mat(l->W_gate, DF * D,  s_d,  rng);
            delta_init_mat(l->W_up,   DF * D,  s_d,  rng);
            delta_init_mat(l->W_down, D  * DF, 0.5f * s_df, rng);
        } else {
            memset(l->W_q,    0, D  * D  * sizeof(float));
            memset(l->W_k,    0, KV * D  * sizeof(float));
            memset(l->W_v,    0, KV * D  * sizeof(float));
            memset(l->W_o,    0, D  * D  * sizeof(float));
            memset(l->W_gate, 0, DF * D  * sizeof(float));
            memset(l->W_up,   0, DF * D  * sizeof(float));
            memset(l->W_down, 0, D  * DF * sizeof(float));
        }
    }
    return 0;
}

int delta_layer_init(DeltaLayer *l, int d_model, int d_ff, int n_heads,
                     int conv_k, float rms_eps, bool for_q8_load, HopeRng *rng) {
    return delta_layer_init_ex(l, d_model, d_ff, n_heads, n_heads, conv_k, rms_eps,
                               false, 0, 1000000.0f, for_q8_load, rng);
}

void delta_layer_free(DeltaLayer *l) {
    free(l->rms1_w);   free(l->rms2_w);   free(l->o_norm_w);
    free(l->conv_q_w); free(l->conv_k_w); free(l->conv_v_w);
    free(l->W_g);      free(l->b_g);      free(l->W_beta);   free(l->b_beta);
    free(l->q_norm_w); free(l->k_norm_w);
    free(l->W_q);      free(l->W_k);      free(l->W_v);      free(l->W_o);
    free(l->W_gate);   free(l->W_up);     free(l->W_down);
    q8_matrix_free(&l->qW_q);    q8_matrix_free(&l->qW_k);
    q8_matrix_free(&l->qW_v);    q8_matrix_free(&l->qW_o);
    q8_matrix_free(&l->qW_gate); q8_matrix_free(&l->qW_up);
    q8_matrix_free(&l->qW_down);
    q4_matrix_free(&l->q4W_q);    q4_matrix_free(&l->q4W_k);
    q4_matrix_free(&l->q4W_v);    q4_matrix_free(&l->q4W_o);
    q4_matrix_free(&l->q4W_gate); q4_matrix_free(&l->q4W_up);
    q4_matrix_free(&l->q4W_down);
    memset(l, 0, sizeof(*l));
}

size_t delta_layer_num_params(const DeltaLayer *l) {
    size_t D   = (size_t)l->d_model;
    size_t DF  = (size_t)l->d_ff;
    size_t Hkv = (size_t)l->n_kv_heads;
    size_t dh  = (size_t)l->head_dim;
    size_t KV  = Hkv * dh;
    size_t K   = (size_t)l->conv_k;
    size_t bulk = 2 * D * D + 2 * KV * D + 3 * D * DF;
    if (l->is_swa) {
        return 2 * D + 2 * dh + bulk;
    }
    return 2 * D + dh + (D + 2 * KV) * K + 2 * Hkv * D + 2 * Hkv + bulk;
}

int delta_layer_quantize_q8(DeltaLayer *l) {
    if (l->has_q8) return 0;
    if (l->has_q4) return -1;
    const int D  = l->d_model;
    const int DF = l->d_ff;
    const int KV = l->n_kv_heads * l->head_dim;
    if (q8_matrix_quantize(&l->qW_q,    l->W_q,    D,  D)  != 0 ||
        q8_matrix_quantize(&l->qW_k,    l->W_k,    KV, D)  != 0 ||
        q8_matrix_quantize(&l->qW_v,    l->W_v,    KV, D)  != 0 ||
        q8_matrix_quantize(&l->qW_o,    l->W_o,    D,  D)  != 0 ||
        q8_matrix_quantize(&l->qW_gate, l->W_gate, DF, D)  != 0 ||
        q8_matrix_quantize(&l->qW_up,   l->W_up,   DF, D)  != 0 ||
        q8_matrix_quantize(&l->qW_down, l->W_down, D,  DF) != 0) {
        q8_matrix_free(&l->qW_q);    q8_matrix_free(&l->qW_k);
        q8_matrix_free(&l->qW_v);    q8_matrix_free(&l->qW_o);
        q8_matrix_free(&l->qW_gate); q8_matrix_free(&l->qW_up);
        q8_matrix_free(&l->qW_down);
        return -1;
    }
    free(l->W_q);    l->W_q    = NULL;
    free(l->W_k);    l->W_k    = NULL;
    free(l->W_v);    l->W_v    = NULL;
    free(l->W_o);    l->W_o    = NULL;
    free(l->W_gate); l->W_gate = NULL;
    free(l->W_up);   l->W_up   = NULL;
    free(l->W_down); l->W_down = NULL;
    l->has_q8 = true;
    return 0;
}

int delta_layer_quantize_q4(DeltaLayer *l) {
    if (l->has_q4) return 0;
    const int D  = l->d_model;
    const int DF = l->d_ff;
    const int KV = l->n_kv_heads * l->head_dim;
    if (l->has_q8) {
        if (q4_matrix_from_q8(&l->q4W_q,    &l->qW_q)    != 0 ||
            q4_matrix_from_q8(&l->q4W_k,    &l->qW_k)    != 0 ||
            q4_matrix_from_q8(&l->q4W_v,    &l->qW_v)    != 0 ||
            q4_matrix_from_q8(&l->q4W_o,    &l->qW_o)    != 0 ||
            q4_matrix_from_q8(&l->q4W_gate, &l->qW_gate) != 0 ||
            q4_matrix_from_q8(&l->q4W_up,   &l->qW_up)   != 0 ||
            q4_matrix_from_q8(&l->q4W_down, &l->qW_down) != 0) {
            q4_matrix_free(&l->q4W_q);    q4_matrix_free(&l->q4W_k);
            q4_matrix_free(&l->q4W_v);    q4_matrix_free(&l->q4W_o);
            q4_matrix_free(&l->q4W_gate); q4_matrix_free(&l->q4W_up);
            q4_matrix_free(&l->q4W_down);
            return -1;
        }
        q8_matrix_free(&l->qW_q);    q8_matrix_free(&l->qW_k);
        q8_matrix_free(&l->qW_v);    q8_matrix_free(&l->qW_o);
        q8_matrix_free(&l->qW_gate); q8_matrix_free(&l->qW_up);
        q8_matrix_free(&l->qW_down);
        l->has_q8 = false;
        l->has_q4 = true;
        return 0;
    }
    if (q4_matrix_quantize(&l->q4W_q,    l->W_q,    D,  D)  != 0 ||
        q4_matrix_quantize(&l->q4W_k,    l->W_k,    KV, D)  != 0 ||
        q4_matrix_quantize(&l->q4W_v,    l->W_v,    KV, D)  != 0 ||
        q4_matrix_quantize(&l->q4W_o,    l->W_o,    D,  D)  != 0 ||
        q4_matrix_quantize(&l->q4W_gate, l->W_gate, DF, D)  != 0 ||
        q4_matrix_quantize(&l->q4W_up,   l->W_up,   DF, D)  != 0 ||
        q4_matrix_quantize(&l->q4W_down, l->W_down, D,  DF) != 0) {
        q4_matrix_free(&l->q4W_q);    q4_matrix_free(&l->q4W_k);
        q4_matrix_free(&l->q4W_v);    q4_matrix_free(&l->q4W_o);
        q4_matrix_free(&l->q4W_gate); q4_matrix_free(&l->q4W_up);
        q4_matrix_free(&l->q4W_down);
        return -1;
    }
    free(l->W_q);    l->W_q    = NULL;
    free(l->W_k);    l->W_k    = NULL;
    free(l->W_v);    l->W_v    = NULL;
    free(l->W_o);    l->W_o    = NULL;
    free(l->W_gate); l->W_gate = NULL;
    free(l->W_up);   l->W_up   = NULL;
    free(l->W_down); l->W_down = NULL;
    l->has_q4 = true;
    return 0;
}

int delta_state_init(DeltaState *st, const DeltaLayer *l) {
    memset(st, 0, sizeof(*st));
    st->d_model    = l->d_model;
    st->d_ff       = l->d_ff;
    st->n_heads    = l->n_heads;
    st->n_kv_heads = l->n_kv_heads;
    st->head_dim   = l->head_dim;
    st->conv_k     = l->conv_k;
    st->is_swa     = l->is_swa;
    st->swa_window = l->swa_window;

    const size_t D   = (size_t)l->d_model;
    const size_t DF  = (size_t)l->d_ff;
    const size_t KV  = (size_t)l->n_kv_heads * (size_t)l->head_dim;
    const size_t qsz = (D > DF) ? D : DF;

    if (l->is_swa) {
        const size_t W = (size_t)l->swa_window;
        st->k_ring = (float *)calloc(W * KV, sizeof(float));
        st->v_ring = (float *)calloc(W * KV, sizeof(float));
        st->scores = (float *)malloc(W * sizeof(float));
        if (!st->k_ring || !st->v_ring || !st->scores) {
            delta_state_free(st);
            return -1;
        }
    } else {
        const size_t Ssz   = (size_t)l->n_kv_heads * (size_t)l->head_dim * (size_t)l->head_dim;
        const size_t hm    = (size_t)(l->conv_k > 1 ? l->conv_k - 1 : 1);
        st->S       = (float *)calloc(Ssz,     sizeof(float));
        st->cq_hist = (float *)calloc(hm * D,  sizeof(float));
        st->ck_hist = (float *)calloc(hm * KV, sizeof(float));
        st->cv_hist = (float *)calloc(hm * KV, sizeof(float));
        if (!st->S || !st->cq_hist || !st->ck_hist || !st->cv_hist) {
            delta_state_free(st);
            return -1;
        }
    }

    st->u     = (float *)malloc(D  * sizeof(float));
    st->q     = (float *)malloc(D  * sizeof(float));
    st->k     = (float *)malloc(KV * sizeof(float));
    st->v     = (float *)malloc(KV * sizeof(float));
    st->o     = (float *)malloc(D  * sizeof(float));
    st->x_mid = (float *)malloc(D  * sizeof(float));
    st->a     = (float *)malloc(DF * sizeof(float));
    st->b     = (float *)malloc(DF * sizeof(float));
    st->xq16  = (int16_t *)malloc(qsz * sizeof(int16_t));
    st->xb    = (Q8ActBlock *)malloc(((qsz + Q4_BLK - 1) / Q4_BLK) * sizeof(Q8ActBlock));

    if (!st->u || !st->q || !st->k || !st->v || !st->o ||
        !st->x_mid || !st->a || !st->b || !st->xq16 || !st->xb) {
        delta_state_free(st);
        return -1;
    }
    return 0;
}

void delta_state_reset(DeltaState *st) {
    if (st->is_swa) {
        if (st->k_ring && st->v_ring) {
            size_t rsz = (size_t)st->swa_window * (size_t)st->n_kv_heads * (size_t)st->head_dim;
            memset(st->k_ring, 0, rsz * sizeof(float));
            memset(st->v_ring, 0, rsz * sizeof(float));
        }
        st->ring_pos = 0;
        st->ring_len = 0;
        st->step_pos = 0;
        return;
    }
    if (!st->S) return;
    size_t Ssz = (size_t)st->n_kv_heads * (size_t)st->head_dim * (size_t)st->head_dim;
    size_t hm  = (size_t)(st->conv_k > 1 ? st->conv_k - 1 : 1);
    size_t KV  = (size_t)st->n_kv_heads * (size_t)st->head_dim;
    memset(st->S,       0, Ssz * sizeof(float));
    memset(st->cq_hist, 0, hm * (size_t)st->d_model * sizeof(float));
    memset(st->ck_hist, 0, hm * KV * sizeof(float));
    memset(st->cv_hist, 0, hm * KV * sizeof(float));
}

void delta_state_free(DeltaState *st) {
    free(st->S); free(st->cq_hist); free(st->ck_hist); free(st->cv_hist);
    free(st->k_ring); free(st->v_ring); free(st->scores);
    free(st->u); free(st->q); free(st->k); free(st->v); free(st->o);
    free(st->x_mid); free(st->a); free(st->b); free(st->xq16); free(st->xb);
    memset(st, 0, sizeof(*st));
}

void delta_layer_forward(const DeltaLayer *l, DeltaState *st,
                         const float *x_in, float *y_out) {
    const int D      = l->d_model;
    const int DF     = l->d_ff;
    const int H      = l->n_heads;
    const int Hkv    = l->n_kv_heads;
    const int dh     = l->head_dim;
    const int KV     = Hkv * dh;
    const int groups = H / Hkv;

    /* 1. Pre-RMSNorm + Q/K/V projections */
    delta_rmsnorm(x_in, l->rms1_w, st->u, D, l->rms_eps);
    if (l->has_q4) {
        q4_quantize_vec_blocks(st->u, D, st->xb);
        q4_matvec(&l->q4W_q, st->xb, st->q, 0, 1);
        q4_matvec(&l->q4W_k, st->xb, st->k, 0, 1);
        q4_matvec(&l->q4W_v, st->xb, st->v, 0, 1);
    } else if (l->has_q8) {
        float sc_u = 0.0f;
        q8_quantize_vec_i16(st->u, D, st->xq16, &sc_u);
        q8_matvec_i16(&l->qW_q, st->xq16, sc_u, st->q, 0, 1);
        q8_matvec_i16(&l->qW_k, st->xq16, sc_u, st->k, 0, 1);
        q8_matvec_i16(&l->qW_v, st->xq16, sc_u, st->v, 0, 1);
    } else {
        delta_matvec_fp32(l->W_q, D,  D, st->u, st->q, 0);
        delta_matvec_fp32(l->W_k, KV, D, st->u, st->k, 0);
        delta_matvec_fp32(l->W_v, KV, D, st->u, st->v, 0);
    }

    if (l->is_swa) {
        /* Mode B: Exact O(1) Ring-Buffer Sliding-Window Attention (Qwen3 QK-Norm + NeoX RoPE) */
        const uint64_t pos = st->step_pos;
        for (int h = 0; h < H; h++) {
            float *qh = st->q + (size_t)h * (size_t)dh;
            delta_rmsnorm(qh, l->q_norm_w, qh, dh, l->rms_eps);
            delta_apply_rope_neox(qh, dh, pos, l->rope_theta);
        }
        for (int kh = 0; kh < Hkv; kh++) {
            float *khp = st->k + (size_t)kh * (size_t)dh;
            delta_rmsnorm(khp, l->k_norm_w, khp, dh, l->rms_eps);
            delta_apply_rope_neox(khp, dh, pos, l->rope_theta);
        }

        /* Write into fixed W-slot ring buffer */
        const int W = l->swa_window;
        const size_t slot_off = (size_t)st->ring_pos * (size_t)KV;
        memcpy(st->k_ring + slot_off, st->k, (size_t)KV * sizeof(float));
        memcpy(st->v_ring + slot_off, st->v, (size_t)KV * sizeof(float));
        st->ring_pos = (st->ring_pos + 1) % W;
        if (st->ring_len < W) st->ring_len++;
        st->step_pos++;

        const int n_valid = st->ring_len;
        const float scale = 1.0f / sqrtf((float)dh);
        float *scores = st->scores;

        for (int h = 0; h < H; h++) {
            const int kh = h / groups;
            const float *qh = st->q + (size_t)h * (size_t)dh;
            float *oh = st->o + (size_t)h * (size_t)dh;
            const size_t kh_off = (size_t)kh * (size_t)dh;

            float max_s = -1e30f;
            for (int j = 0; j < n_valid; j++) {
                const float *kj = st->k_ring + (size_t)j * (size_t)KV + kh_off;
                float s = delta_dot_f(qh, kj, dh) * scale;
                scores[j] = s;
                if (s > max_s) max_s = s;
            }
            float sum_e = 0.0f;
            for (int j = 0; j < n_valid; j++) {
                float e = expf(scores[j] - max_s);
                scores[j] = e;
                sum_e += e;
            }
            float inv_e = 1.0f / (sum_e + 1e-12f);

            memset(oh, 0, (size_t)dh * sizeof(float));
            for (int j = 0; j < n_valid; j++) {
                float w = scores[j] * inv_e;
                const float *vj = st->v_ring + (size_t)j * (size_t)KV + kh_off;
                delta_axpy_f(oh, vj, w, dh);
            }
        }
    } else {
        /* Mode A: Short causal depthwise Conv1D (k=4) + SiLU on q, k, v */
        delta_causal_conv1d_silu(st->q, st->cq_hist, l->conv_q_w, D,  l->conv_k);
        delta_causal_conv1d_silu(st->k, st->ck_hist, l->conv_k_w, KV, l->conv_k);
        delta_causal_conv1d_silu(st->v, st->cv_hist, l->conv_v_w, KV, l->conv_k);

        /* Per-KV-head O(1) Grouped-Query Gated Delta-Rule update */
        for (int kh = 0; kh < Hkv; kh++) {
            float *khp = st->k + (size_t)kh * (size_t)dh;
            const float *vhp = st->v + (size_t)kh * (size_t)dh;
            float *Skh = st->S + (size_t)kh * (size_t)dh * (size_t)dh;

            /* L2-normalize k_kh and all query heads belonging to this KV group */
            float k_inv = 1.0f / sqrtf(delta_dot_f(khp, khp, dh) + 1e-6f);
            for (int i = 0; i < dh; i++) khp[i] *= k_inv;

            const int h0 = kh * groups;
            for (int gi = 0; gi < groups; gi++) {
                float *qh = st->q + (size_t)(h0 + gi) * (size_t)dh;
                float q_inv = 1.0f / sqrtf(delta_dot_f(qh, qh, dh) + 1e-6f);
                for (int i = 0; i < dh; i++) qh[i] *= q_inv;
            }

            /* FP32 scalar decay g_kh and write gate beta_kh */
            float g_h    = hope_sigmoid_f(l->b_g[kh]    + delta_dot_f(l->W_g    + (size_t)kh * (size_t)D, st->u, D));
            float beta_h = hope_sigmoid_f(l->b_beta[kh] + delta_dot_f(l->W_beta + (size_t)kh * (size_t)D, st->u, D));

            /* Fused decay + Delta-Rule rank-1 overwrite + multi-query readout per row r of S_kh */
#if HOPE_DELTA_SSE2
            __m128 vg = _mm_set1_ps(g_h);
            for (int r = 0; r < dh; r++) {
                float *row = Skh + (size_t)r * (size_t)dh;
                /* Step A: row *= g_h AND pred = dot(row_dec, khp) */
                __m128 acc_p0 = _mm_setzero_ps();
                __m128 acc_p1 = _mm_setzero_ps();
                int c = 0;
                for (; c + 7 < dh; c += 8) {
                    __m128 s0 = _mm_mul_ps(_mm_loadu_ps(row + c),     vg);
                    __m128 s1 = _mm_mul_ps(_mm_loadu_ps(row + c + 4), vg);
                    _mm_storeu_ps(row + c,     s0);
                    _mm_storeu_ps(row + c + 4, s1);
                    acc_p0 = _mm_add_ps(acc_p0, _mm_mul_ps(s0, _mm_loadu_ps(khp + c)));
                    acc_p1 = _mm_add_ps(acc_p1, _mm_mul_ps(s1, _mm_loadu_ps(khp + c + 4)));
                }
                acc_p0 = _mm_add_ps(acc_p0, acc_p1);
                for (; c + 3 < dh; c += 4) {
                    __m128 s0 = _mm_mul_ps(_mm_loadu_ps(row + c), vg);
                    _mm_storeu_ps(row + c, s0);
                    acc_p0 = _mm_add_ps(acc_p0, _mm_mul_ps(s0, _mm_loadu_ps(khp + c)));
                }
                __m128 sh = _mm_shuffle_ps(acc_p0, acc_p0, _MM_SHUFFLE(2, 3, 0, 1));
                acc_p0 = _mm_add_ps(acc_p0, sh);
                sh = _mm_movehl_ps(sh, acc_p0);
                acc_p0 = _mm_add_ss(acc_p0, sh);
                float pred = _mm_cvtss_f32(acc_p0);
                for (; c < dh; c++) { row[c] *= g_h; pred += row[c] * khp[c]; }

                /* Step B: row += delta * khp AND readout first query head in one pass */
                float delta = beta_h * (vhp[r] - pred);
                __m128 vd = _mm_set1_ps(delta);
                const float *qh0 = st->q + (size_t)h0 * (size_t)dh;
                __m128 acc_o0 = _mm_setzero_ps();
                __m128 acc_o1 = _mm_setzero_ps();
                c = 0;
                for (; c + 7 < dh; c += 8) {
                    __m128 r0 = _mm_add_ps(_mm_loadu_ps(row + c),     _mm_mul_ps(vd, _mm_loadu_ps(khp + c)));
                    __m128 r1 = _mm_add_ps(_mm_loadu_ps(row + c + 4), _mm_mul_ps(vd, _mm_loadu_ps(khp + c + 4)));
                    _mm_storeu_ps(row + c,     r0);
                    _mm_storeu_ps(row + c + 4, r1);
                    acc_o0 = _mm_add_ps(acc_o0, _mm_mul_ps(r0, _mm_loadu_ps(qh0 + c)));
                    acc_o1 = _mm_add_ps(acc_o1, _mm_mul_ps(r1, _mm_loadu_ps(qh0 + c + 4)));
                }
                acc_o0 = _mm_add_ps(acc_o0, acc_o1);
                for (; c + 3 < dh; c += 4) {
                    __m128 r0 = _mm_add_ps(_mm_loadu_ps(row + c), _mm_mul_ps(vd, _mm_loadu_ps(khp + c)));
                    _mm_storeu_ps(row + c, r0);
                    acc_o0 = _mm_add_ps(acc_o0, _mm_mul_ps(r0, _mm_loadu_ps(qh0 + c)));
                }
                sh = _mm_shuffle_ps(acc_o0, acc_o0, _MM_SHUFFLE(2, 3, 0, 1));
                acc_o0 = _mm_add_ps(acc_o0, sh);
                sh = _mm_movehl_ps(sh, acc_o0);
                acc_o0 = _mm_add_ss(acc_o0, sh);
                float oval0 = _mm_cvtss_f32(acc_o0);
                for (; c < dh; c++) { row[c] += delta * khp[c]; oval0 += row[c] * qh0[c]; }
                st->o[(size_t)h0 * (size_t)dh + (size_t)r] = oval0;

                /* Additional GQA query heads sharing this updated row (still hot in L1!) */
                for (int gi = 1; gi < groups; gi++) {
                    const float *qhg = st->q + (size_t)(h0 + gi) * (size_t)dh;
                    st->o[(size_t)(h0 + gi) * (size_t)dh + (size_t)r] = delta_dot_f(row, qhg, dh);
                }
            }
#else
            for (int r = 0; r < dh; r++) {
                float *row = Skh + (size_t)r * (size_t)dh;
                float pred = 0.0f;
                for (int c = 0; c < dh; c++) {
                    row[c] *= g_h;
                    pred += row[c] * khp[c];
                }
                float delta = beta_h * (vhp[r] - pred);
                for (int c = 0; c < dh; c++) {
                    row[c] += delta * khp[c];
                }
                for (int gi = 0; gi < groups; gi++) {
                    const float *qhg = st->q + (size_t)(h0 + gi) * (size_t)dh;
                    st->o[(size_t)(h0 + gi) * (size_t)dh + (size_t)r] = delta_dot_f(row, qhg, dh);
                }
            }
#endif
            /* Per-head output RMSNorm */
            for (int gi = 0; gi < groups; gi++) {
                float *oh = st->o + (size_t)(h0 + gi) * (size_t)dh;
                delta_rmsnorm(oh, l->o_norm_w, oh, dh, l->rms_eps);
            }
        }
    }

    /* 4. Output projection + Residual 1 */
    memcpy(st->x_mid, x_in, (size_t)D * sizeof(float));
    if (l->has_q4) {
        q4_quantize_vec_blocks(st->o, D, st->xb);
        q4_matvec(&l->q4W_o, st->xb, st->x_mid, 1, 1);
    } else if (l->has_q8) {
        float sc_o = 0.0f;
        q8_quantize_vec_i16(st->o, D, st->xq16, &sc_o);
        q8_matvec_i16(&l->qW_o, st->xq16, sc_o, st->x_mid, 1, 1);
    } else {
        delta_matvec_fp32(l->W_o, D, D, st->o, st->x_mid, 1);
    }

    /* 5. Decoupled SwiGLU sub-block (exact Qwen3/SmolLM2/Llama shape) + Residual 2 */
    delta_rmsnorm(st->x_mid, l->rms2_w, st->u, D, l->rms_eps);
    if (l->has_q4) {
        q4_quantize_vec_blocks(st->u, D, st->xb);
        q4_matvec(&l->q4W_gate, st->xb, st->a, 0, 1);
        q4_matvec(&l->q4W_up,   st->xb, st->b, 0, 1);
    } else if (l->has_q8) {
        float sc_u2 = 0.0f;
        q8_quantize_vec_i16(st->u, D, st->xq16, &sc_u2);
        q8_matvec_i16(&l->qW_gate, st->xq16, sc_u2, st->a, 0, 1);
        q8_matvec_i16(&l->qW_up,   st->xq16, sc_u2, st->b, 0, 1);
    } else {
        delta_matvec_fp32(l->W_gate, DF, D, st->u, st->a, 0);
        delta_matvec_fp32(l->W_up,   DF, D, st->u, st->b, 0);
    }
    for (int i = 0; i < DF; i++) st->a[i] = delta_silu_f(st->a[i]) * st->b[i];

    memcpy(y_out, st->x_mid, (size_t)D * sizeof(float));
    if (l->has_q4) {
        q4_quantize_vec_blocks(st->a, DF, st->xb);
        q4_matvec(&l->q4W_down, st->xb, y_out, 1, 1);
    } else if (l->has_q8) {
        float sc_a = 0.0f;
        q8_quantize_vec_i16(st->a, DF, st->xq16, &sc_a);
        q8_matvec_i16(&l->qW_down, st->xq16, sc_a, y_out, 1, 1);
    } else {
        delta_matvec_fp32(l->W_down, D, DF, st->a, y_out, 1);
    }
}

int delta_layer_save_ex(const DeltaLayer *l, FILE *fp, bool is_v8) {
    const size_t D   = (size_t)l->d_model;
    const size_t DF  = (size_t)l->d_ff;
    const size_t Hkv = (size_t)l->n_kv_heads;
    const size_t dh  = (size_t)l->head_dim;
    const size_t KV  = Hkv * dh;
    const size_t K   = (size_t)l->conv_k;

    int ok = 1;
    ok &= (fwrite(l->rms1_w, sizeof(float), D, fp) == D);
    ok &= (fwrite(l->rms2_w, sizeof(float), D, fp) == D);
    if (is_v8 && l->is_swa) {
        ok &= (fwrite(l->q_norm_w, sizeof(float), dh, fp) == dh);
        ok &= (fwrite(l->k_norm_w, sizeof(float), dh, fp) == dh);
    } else {
        ok &= (fwrite(l->o_norm_w, sizeof(float), dh,      fp) == dh);
        ok &= (fwrite(l->conv_q_w, sizeof(float), D  * K,  fp) == D  * K);
        ok &= (fwrite(l->conv_k_w, sizeof(float), KV * K,  fp) == KV * K);
        ok &= (fwrite(l->conv_v_w, sizeof(float), KV * K,  fp) == KV * K);
        ok &= (fwrite(l->W_g,      sizeof(float), Hkv * D, fp) == Hkv * D);
        ok &= (fwrite(l->b_g,      sizeof(float), Hkv,     fp) == Hkv);
        ok &= (fwrite(l->W_beta,   sizeof(float), Hkv * D, fp) == Hkv * D);
        ok &= (fwrite(l->b_beta,   sizeof(float), Hkv,     fp) == Hkv);
    }

    if (l->has_q4) {
        ok &= (q4_matrix_save(&l->q4W_q,    fp) == 0);
        ok &= (q4_matrix_save(&l->q4W_k,    fp) == 0);
        ok &= (q4_matrix_save(&l->q4W_v,    fp) == 0);
        ok &= (q4_matrix_save(&l->q4W_o,    fp) == 0);
        ok &= (q4_matrix_save(&l->q4W_gate, fp) == 0);
        ok &= (q4_matrix_save(&l->q4W_up,   fp) == 0);
        ok &= (q4_matrix_save(&l->q4W_down, fp) == 0);
    } else if (l->has_q8) {
        ok &= (q8_matrix_save(&l->qW_q,    fp) == 0);
        ok &= (q8_matrix_save(&l->qW_k,    fp) == 0);
        ok &= (q8_matrix_save(&l->qW_v,    fp) == 0);
        ok &= (q8_matrix_save(&l->qW_o,    fp) == 0);
        ok &= (q8_matrix_save(&l->qW_gate, fp) == 0);
        ok &= (q8_matrix_save(&l->qW_up,   fp) == 0);
        ok &= (q8_matrix_save(&l->qW_down, fp) == 0);
    } else {
        ok &= (fwrite(l->W_q,    sizeof(float), D  * D,  fp) == D  * D);
        ok &= (fwrite(l->W_k,    sizeof(float), KV * D,  fp) == KV * D);
        ok &= (fwrite(l->W_v,    sizeof(float), KV * D,  fp) == KV * D);
        ok &= (fwrite(l->W_o,    sizeof(float), D  * D,  fp) == D  * D);
        ok &= (fwrite(l->W_gate, sizeof(float), DF * D,  fp) == DF * D);
        ok &= (fwrite(l->W_up,   sizeof(float), DF * D,  fp) == DF * D);
        ok &= (fwrite(l->W_down, sizeof(float), D  * DF, fp) == D  * DF);
    }
    return ok ? 0 : -1;
}

int delta_layer_save(const DeltaLayer *l, FILE *fp) {
    return delta_layer_save_ex(l, fp, l->is_swa || (l->n_kv_heads != l->n_heads));
}

int delta_layer_load_v8(DeltaLayer *l, FILE *fp, int quant_mode, bool is_v8) {
    const size_t D   = (size_t)l->d_model;
    const size_t DF  = (size_t)l->d_ff;
    const size_t Hkv = (size_t)l->n_kv_heads;
    const size_t dh  = (size_t)l->head_dim;
    const size_t KV  = Hkv * dh;
    const size_t K   = (size_t)l->conv_k;

    int ok = 1;
    ok &= (fread(l->rms1_w, sizeof(float), D, fp) == D);
    ok &= (fread(l->rms2_w, sizeof(float), D, fp) == D);
    if (is_v8 && l->is_swa) {
        ok &= (fread(l->q_norm_w, sizeof(float), dh, fp) == dh);
        ok &= (fread(l->k_norm_w, sizeof(float), dh, fp) == dh);
    } else {
        ok &= (fread(l->o_norm_w, sizeof(float), dh,      fp) == dh);
        ok &= (fread(l->conv_q_w, sizeof(float), D  * K,  fp) == D  * K);
        ok &= (fread(l->conv_k_w, sizeof(float), KV * K,  fp) == KV * K);
        ok &= (fread(l->conv_v_w, sizeof(float), KV * K,  fp) == KV * K);
        ok &= (fread(l->W_g,      sizeof(float), Hkv * D, fp) == Hkv * D);
        ok &= (fread(l->b_g,      sizeof(float), Hkv,     fp) == Hkv);
        ok &= (fread(l->W_beta,   sizeof(float), Hkv * D, fp) == Hkv * D);
        ok &= (fread(l->b_beta,   sizeof(float), Hkv,     fp) == Hkv);
    }

    if (quant_mode == 2) {
        ok &= (q4_matrix_load(&l->q4W_q,    fp) == 0);
        ok &= (q4_matrix_load(&l->q4W_k,    fp) == 0);
        ok &= (q4_matrix_load(&l->q4W_v,    fp) == 0);
        ok &= (q4_matrix_load(&l->q4W_o,    fp) == 0);
        ok &= (q4_matrix_load(&l->q4W_gate, fp) == 0);
        ok &= (q4_matrix_load(&l->q4W_up,   fp) == 0);
        ok &= (q4_matrix_load(&l->q4W_down, fp) == 0);
        l->has_q4 = (ok != 0);
        l->has_q8 = false;
    } else if (quant_mode == 1) {
        ok &= (q8_matrix_load(&l->qW_q,    fp) == 0);
        ok &= (q8_matrix_load(&l->qW_k,    fp) == 0);
        ok &= (q8_matrix_load(&l->qW_v,    fp) == 0);
        ok &= (q8_matrix_load(&l->qW_o,    fp) == 0);
        ok &= (q8_matrix_load(&l->qW_gate, fp) == 0);
        ok &= (q8_matrix_load(&l->qW_up,   fp) == 0);
        ok &= (q8_matrix_load(&l->qW_down, fp) == 0);
        l->has_q8 = (ok != 0);
        l->has_q4 = false;
    } else {
        ok &= (fread(l->W_q,    sizeof(float), D  * D,  fp) == D  * D);
        ok &= (fread(l->W_k,    sizeof(float), KV * D,  fp) == KV * D);
        ok &= (fread(l->W_v,    sizeof(float), KV * D,  fp) == KV * D);
        ok &= (fread(l->W_o,    sizeof(float), D  * D,  fp) == D  * D);
        ok &= (fread(l->W_gate, sizeof(float), DF * D,  fp) == DF * D);
        ok &= (fread(l->W_up,   sizeof(float), DF * D,  fp) == DF * D);
        ok &= (fread(l->W_down, sizeof(float), D  * DF, fp) == D  * DF);
        l->has_q8 = false;
        l->has_q4 = false;
    }
    return ok ? 0 : -1;
}

int delta_layer_load_ex(DeltaLayer *l, FILE *fp, int quant_mode) {
    return delta_layer_load_v8(l, fp, quant_mode, false);
}

int delta_layer_load(DeltaLayer *l, FILE *fp, bool is_q8) {
    return delta_layer_load_ex(l, fp, is_q8 ? 1 : 0);
}
