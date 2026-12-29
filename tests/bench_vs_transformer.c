#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#  define BENCH_SSE2 1
#  include <emmintrin.h>
#else
#  define BENCH_SSE2 0
#endif

#include "hope/common.h"
#include "hope/model.h"

/* ============================================================================
 * Portable SSE2 dot / axpy helpers (shared fairly with Transformer baseline!)
 * ============================================================================ */
#if BENCH_SSE2
static inline float b_hsum(__m128 v) {
    __m128 shuf = _mm_shuffle_ps(v, v, _MM_SHUFFLE(2, 3, 0, 1));
    __m128 sums = _mm_add_ps(v, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}
static inline float b_dot(const float *a, const float *b, int n) {
    __m128 acc0 = _mm_setzero_ps(), acc1 = _mm_setzero_ps();
    int i = 0;
    for (; i + 7 < n; i += 8) {
        acc0 = _mm_add_ps(acc0, _mm_mul_ps(_mm_loadu_ps(a + i),     _mm_loadu_ps(b + i)));
        acc1 = _mm_add_ps(acc1, _mm_mul_ps(_mm_loadu_ps(a + i + 4), _mm_loadu_ps(b + i + 4)));
    }
    acc0 = _mm_add_ps(acc0, acc1);
    for (; i + 3 < n; i += 4) acc0 = _mm_add_ps(acc0, _mm_mul_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i)));
    float s = b_hsum(acc0);
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}
static inline void b_axpy(float *dst, const float *src, float alpha, int n) {
    __m128 va = _mm_set1_ps(alpha);
    int i = 0;
    for (; i + 3 < n; i += 4) {
        _mm_storeu_ps(dst + i, _mm_add_ps(_mm_loadu_ps(dst + i), _mm_mul_ps(va, _mm_loadu_ps(src + i))));
    }
    for (; i < n; i++) dst[i] += alpha * src[i];
}
#else
static inline float b_dot(const float *a, const float *b, int n) {
    float s = 0.0f; for (int i = 0; i < n; i++) s += a[i] * b[i]; return s;
}
static inline void b_axpy(float *dst, const float *src, float alpha, int n) {
    for (int i = 0; i < n; i++) dst[i] += alpha * src[i];
}
#endif

/* ============================================================================
 * Clean, Modern Pure-C11 Causal Transformer Baseline (Pre-RMSNorm + RoPE + SwiGLU + Exact BPTT)
 * ============================================================================ */
#define TF_MAX_L 8

typedef struct {
    int V, D, L, n_heads, head_dim, D_ff;
    float *param_buf;
    size_t num_params;

    float *E;                     /* [V * D] */
    float *rms1[TF_MAX_L];        /* [D] */
    float *Wq[TF_MAX_L], *Wk[TF_MAX_L], *Wv[TF_MAX_L], *Wo[TF_MAX_L]; /* [D * D] */
    float *rms2[TF_MAX_L];        /* [D] */
    float *Wa[TF_MAX_L], *Wb[TF_MAX_L]; /* [D_ff * D] */
    float *Wout[TF_MAX_L];        /* [D * D_ff] */
    float *rms_f;                 /* [D] */
    float *Wlm;                   /* [V * D] */
} TfModel;

static void tf_bind(TfModel *m, float *buf) {
    size_t p = 0;
    size_t V = (size_t)m->V, D = (size_t)m->D, Dff = (size_t)m->D_ff;
    m->E = buf + p; p += V * D;
    for (int l = 0; l < m->L; l++) {
        m->rms1[l] = buf + p; p += D;
        m->Wq[l]   = buf + p; p += D * D;
        m->Wk[l]   = buf + p; p += D * D;
        m->Wv[l]   = buf + p; p += D * D;
        m->Wo[l]   = buf + p; p += D * D;
        m->rms2[l] = buf + p; p += D;
        m->Wa[l]   = buf + p; p += Dff * D;
        m->Wb[l]   = buf + p; p += Dff * D;
        m->Wout[l] = buf + p; p += D * Dff;
    }
    m->rms_f = buf + p; p += D;
    m->Wlm   = buf + p; p += V * D;
    m->num_params = p;
}

static int tf_init(TfModel *m, int V, int D, int L, int n_heads, int D_ff, uint64_t seed) {
    memset(m, 0, sizeof(*m));
    m->V = V; m->D = D; m->L = L; m->n_heads = n_heads; m->head_dim = D / n_heads; m->D_ff = D_ff;
    tf_bind(m, NULL);
    m->param_buf = (float *)calloc(m->num_params, sizeof(float));
    if (!m->param_buf) return -1;
    tf_bind(m, m->param_buf);

    HopeRng rng;
    hope_rng_seed(&rng, seed);
    float sd   = 1.0f / sqrtf((float)D);
    float sdff = 1.0f / sqrtf((float)D_ff);
    float sres = 1.0f / sqrtf((float)(2 * L));

    for (size_t i = 0; i < (size_t)V * (size_t)D; i++) m->E[i] = hope_rng_normal_f(&rng) * sd;
    for (int l = 0; l < L; l++) {
        for (int j = 0; j < D; j++) { m->rms1[l][j] = 1.0f; m->rms2[l][j] = 1.0f; }
        for (int i = 0; i < D * D; i++) {
            m->Wq[l][i] = hope_rng_normal_f(&rng) * sd;
            m->Wk[l][i] = hope_rng_normal_f(&rng) * sd;
            m->Wv[l][i] = hope_rng_normal_f(&rng) * sd;
            m->Wo[l][i] = hope_rng_normal_f(&rng) * sd * sres;
        }
        for (int i = 0; i < D_ff * D; i++) {
            m->Wa[l][i]   = hope_rng_normal_f(&rng) * sd;
            m->Wb[l][i]   = hope_rng_normal_f(&rng) * sd;
            m->Wout[l][i] = hope_rng_normal_f(&rng) * sdff * sres;
        }
    }
    for (int j = 0; j < D; j++) m->rms_f[j] = 1.0f;
    for (size_t i = 0; i < (size_t)V * (size_t)D; i++) m->Wlm[i] = hope_rng_normal_f(&rng) * sd;
    return 0;
}

static void tf_free(TfModel *m) { free(m->param_buf); memset(m, 0, sizeof(*m)); }

static void apply_rope(float *v, int n_heads, int hd, int pos, int inverse) {
    for (int h = 0; h < n_heads; h++) {
        float *vh = v + h * hd;
        for (int i = 0; i < hd; i += 2) {
            float freq = powf(10000.0f, -(float)i / (float)hd);
            float ang = (float)pos * freq;
            if (inverse) ang = -ang;
            float c = cosf(ang), s = sinf(ang);
            float v0 = vh[i], v1 = vh[i + 1];
            vh[i]     = v0 * c - v1 * s;
            vh[i + 1] = v0 * s + v1 * c;
        }
    }
}

/* Full BPTT training workspace for chunk length T (stores ALL activations — O(T) RAM!) */
typedef struct {
    int T, L, D, D_ff, n_heads, V;
    float *x_in[TF_MAX_L + 1]; /* [T * D] */
    float *xn1[TF_MAX_L];      /* [T * D] */
    float *inv1[TF_MAX_L];     /* [T] */
    float *q[TF_MAX_L], *k[TF_MAX_L], *v[TF_MAX_L]; /* [T * D] */
    float *att[TF_MAX_L];      /* [n_heads * T * T] */
    float *ctx[TF_MAX_L];      /* [T * D] */
    float *x_mid[TF_MAX_L];    /* [T * D] */
    float *xn2[TF_MAX_L];      /* [T * D] */
    float *inv2[TF_MAX_L];     /* [T] */
    float *fa[TF_MAX_L], *fb[TF_MAX_L], *fs[TF_MAX_L]; /* [T * D_ff] */
    float *xf_norm;            /* [T * D] */
    float *inv_f;              /* [T] */
    float *probs;              /* [T * V] */
    float *dx_a, *dx_b, *dq, *dk, *dv, *dctx, *dxn, *dfs, *dfa, *dfb;
} TfTrainWork;

static int tf_work_init(TfTrainWork *w, const TfModel *m, int T) {
    memset(w, 0, sizeof(*w));
    w->T = T; w->L = m->L; w->D = m->D; w->D_ff = m->D_ff; w->n_heads = m->n_heads; w->V = m->V;
    size_t TD = (size_t)T * (size_t)m->D;
    size_t TFF = (size_t)T * (size_t)m->D_ff;
    for (int l = 0; l <= m->L; l++) w->x_in[l] = (float *)calloc(TD, sizeof(float));
    for (int l = 0; l < m->L; l++) {
        w->xn1[l]  = (float *)calloc(TD, sizeof(float));
        w->inv1[l] = (float *)calloc((size_t)T, sizeof(float));
        w->q[l]    = (float *)calloc(TD, sizeof(float));
        w->k[l]    = (float *)calloc(TD, sizeof(float));
        w->v[l]    = (float *)calloc(TD, sizeof(float));
        w->att[l]  = (float *)calloc((size_t)m->n_heads * (size_t)T * (size_t)T, sizeof(float));
        w->ctx[l]  = (float *)calloc(TD, sizeof(float));
        w->x_mid[l]= (float *)calloc(TD, sizeof(float));
        w->xn2[l]  = (float *)calloc(TD, sizeof(float));
        w->inv2[l] = (float *)calloc((size_t)T, sizeof(float));
        w->fa[l]   = (float *)calloc(TFF, sizeof(float));
        w->fb[l]   = (float *)calloc(TFF, sizeof(float));
        w->fs[l]   = (float *)calloc(TFF, sizeof(float));
    }
    w->xf_norm = (float *)calloc(TD, sizeof(float));
    w->inv_f   = (float *)calloc((size_t)T, sizeof(float));
    w->probs   = (float *)calloc((size_t)T * (size_t)m->V, sizeof(float));
    w->dx_a = (float *)calloc(TD, sizeof(float));
    w->dx_b = (float *)calloc(TD, sizeof(float));
    w->dq   = (float *)calloc(TD, sizeof(float));
    w->dk   = (float *)calloc(TD, sizeof(float));
    w->dv   = (float *)calloc(TD, sizeof(float));
    w->dctx = (float *)calloc(TD, sizeof(float));
    w->dxn  = (float *)calloc(TD, sizeof(float));
    w->dfs  = (float *)calloc(TFF, sizeof(float));
    w->dfa  = (float *)calloc(TFF, sizeof(float));
    w->dfb  = (float *)calloc(TFF, sizeof(float));
    return 0;
}

static void tf_work_free(TfTrainWork *w) {
    for (int l = 0; l <= w->L; l++) free(w->x_in[l]);
    for (int l = 0; l < w->L; l++) {
        free(w->xn1[l]); free(w->inv1[l]); free(w->q[l]); free(w->k[l]); free(w->v[l]);
        free(w->att[l]); free(w->ctx[l]); free(w->x_mid[l]); free(w->xn2[l]); free(w->inv2[l]);
        free(w->fa[l]); free(w->fb[l]); free(w->fs[l]);
    }
    free(w->xf_norm); free(w->inv_f); free(w->probs);
    free(w->dx_a); free(w->dx_b); free(w->dq); free(w->dk); free(w->dv);
    free(w->dctx); free(w->dxn); free(w->dfs); free(w->dfa); free(w->dfb);
    memset(w, 0, sizeof(*w));
}

/* Forward + Exact BPTT backward over sequence of length T <= w->T */
static double tf_fwd_bwd_seq(const TfModel *m, TfTrainWork *w,
                             const uint16_t *toks, const uint16_t *tgts, int T,
                             float grad_scale, float label_smooth, float *grad_buf) {
    const int D = m->D, L = m->L, nh = m->n_heads, hd = m->head_dim, Dff = m->D_ff, V = m->V;
    const float inv_sq = 1.0f / sqrtf((float)hd);

    for (int t = 0; t < T; t++) {
        memcpy(w->x_in[0] + t * D, m->E + (size_t)toks[t] * (size_t)D, (size_t)D * sizeof(float));
    }

    /* Forward */
    for (int l = 0; l < L; l++) {
        for (int t = 0; t < T; t++) {
            const float *xt = w->x_in[l] + t * D;
            float *xn = w->xn1[l] + t * D;
            hope_rmsnorm_fwd_f(xt, m->rms1[l], xn, &w->inv1[l][t], D, 1e-6f);
            float *qt = w->q[l] + t * D;
            float *kt = w->k[l] + t * D;
            float *vt = w->v[l] + t * D;
            for (int r = 0; r < D; r++) {
                qt[r] = b_dot(m->Wq[l] + r * D, xn, D);
                kt[r] = b_dot(m->Wk[l] + r * D, xn, D);
                vt[r] = b_dot(m->Wv[l] + r * D, xn, D);
            }
            apply_rope(qt, nh, hd, t, 0);
            apply_rope(kt, nh, hd, t, 0);
        }

        memset(w->ctx[l], 0, (size_t)T * (size_t)D * sizeof(float));
        for (int h = 0; h < nh; h++) {
            float *att_h = w->att[l] + (size_t)h * (size_t)T * (size_t)T;
            for (int t = 0; t < T; t++) {
                const float *qth = w->q[l] + t * D + h * hd;
                float *arow = att_h + t * T;
                float mx = -1e30f;
                for (int s = 0; s <= t; s++) {
                    float sc = b_dot(qth, w->k[l] + s * D + h * hd, hd) * inv_sq;
                    arow[s] = sc;
                    if (sc > mx) mx = sc;
                }
                float sum = 0.0f;
                for (int s = 0; s <= t; s++) { arow[s] = expf(arow[s] - mx); sum += arow[s]; }
                float inv = 1.0f / (sum > 1e-30f ? sum : 1e-30f);
                float *cth = w->ctx[l] + t * D + h * hd;
                for (int s = 0; s <= t; s++) {
                    arow[s] *= inv;
                    b_axpy(cth, w->v[l] + s * D + h * hd, arow[s], hd);
                }
            }
        }

        for (int t = 0; t < T; t++) {
            const float *ct = w->ctx[l] + t * D;
            const float *xt = w->x_in[l] + t * D;
            float *xm = w->x_mid[l] + t * D;
            for (int r = 0; r < D; r++) xm[r] = xt[r] + b_dot(m->Wo[l] + r * D, ct, D);

            float *xn = w->xn2[l] + t * D;
            hope_rmsnorm_fwd_f(xm, m->rms2[l], xn, &w->inv2[l][t], D, 1e-6f);
            float *fa = w->fa[l] + t * Dff, *fb = w->fb[l] + t * Dff, *fs = w->fs[l] + t * Dff;
            for (int r = 0; r < Dff; r++) {
                float a = b_dot(m->Wa[l] + r * D, xn, D);
                float b = b_dot(m->Wb[l] + r * D, xn, D);
                fa[r] = a; fb[r] = b;
                fs[r] = (a * hope_sigmoid_f(a)) * b;
            }
            float *xo = w->x_in[l + 1] + t * D;
            for (int r = 0; r < D; r++) xo[r] = xm[r] + b_dot(m->Wout[l] + r * Dff, fs, Dff);
        }
    }

    double loss = 0.0;
    float logits[BPE_MAX_VOCAB];
    for (int t = 0; t < T; t++) {
        hope_rmsnorm_fwd_f(w->x_in[L] + t * D, m->rms_f, w->xf_norm + t * D, &w->inv_f[t], D, 1e-6f);
        const float *xf = w->xf_norm + t * D;
        for (int v = 0; v < V; v++) logits[v] = b_dot(m->Wlm + (size_t)v * (size_t)D, xf, D);
        hope_softmax_f(logits, w->probs + (size_t)t * (size_t)V, V);
        float pt = w->probs[(size_t)t * (size_t)V + tgts[t]];
        loss += -logf(pt > 1e-12f ? pt : 1e-12f);
    }

    if (!grad_buf) return loss;

    TfModel gm;
    gm = *m;
    tf_bind(&gm, grad_buf);

    /* Backward: LM head + final RMSNorm */
    memset(w->dx_a, 0, (size_t)T * (size_t)D * sizeof(float));
    const float tgt_hi = 1.0f - label_smooth;
    const float tgt_lo = label_smooth / (float)(V - 1);

    for (int t = 0; t < T; t++) {
        const float *pt = w->probs + (size_t)t * (size_t)V;
        const float *xf = w->xf_norm + t * D;
        float dxf[512];
        memset(dxf, 0, (size_t)D * sizeof(float));
        int tg = (int)tgts[t];
        for (int v = 0; v < V; v++) {
            float dy = (pt[v] - (v == tg ? tgt_hi : tgt_lo)) * grad_scale;
            b_axpy(gm.Wlm + (size_t)v * (size_t)D, xf, dy, D);
            b_axpy(dxf, m->Wlm + (size_t)v * (size_t)D, dy, D);
        }
        hope_rmsnorm_bwd_f(w->x_in[L] + t * D, m->rms_f, w->inv_f[t], dxf, w->dx_a + t * D, gm.rms_f, D);
    }

    /* Backward through L blocks (EXACT BPTT) */
    for (int l = L - 1; l >= 0; l--) {
        /* 1. FFN backward */
        memset(w->dx_b, 0, (size_t)T * (size_t)D * sizeof(float));
        for (int t = 0; t < T; t++) {
            const float *dxo = w->dx_a + t * D;
            const float *fs  = w->fs[l] + t * Dff;
            const float *fa  = w->fa[l] + t * Dff;
            const float *fb  = w->fb[l] + t * Dff;
            const float *xn  = w->xn2[l] + t * D;
            float *dfs = w->dfs + t * Dff;
            memset(dfs, 0, (size_t)Dff * sizeof(float));
            for (int r = 0; r < D; r++) {
                float d = dxo[r];
                b_axpy(gm.Wout[l] + r * Dff, fs, d, Dff);
                b_axpy(dfs, m->Wout[l] + r * Dff, d, Dff);
            }
            float dxn2[512];
            memset(dxn2, 0, (size_t)D * sizeof(float));
            for (int r = 0; r < Dff; r++) {
                float a = fa[r], b = fb[r];
                float sa = hope_sigmoid_f(a);
                float dsilu = sa * (1.0f + a * (1.0f - sa));
                float da = dfs[r] * b * dsilu;
                float db = dfs[r] * (a * sa);
                b_axpy(gm.Wa[l] + r * D, xn, da, D);
                b_axpy(gm.Wb[l] + r * D, xn, db, D);
                b_axpy(dxn2, m->Wa[l] + r * D, da, D);
                b_axpy(dxn2, m->Wb[l] + r * D, db, D);
            }
            float dxm[512];
            hope_rmsnorm_bwd_f(w->x_mid[l] + t * D, m->rms2[l], w->inv2[l][t], dxn2, dxm, gm.rms2[l], D);
            for (int j = 0; j < D; j++) w->dx_b[t * D + j] = dxo[j] + dxm[j];
        }

        /* 2. Attention Wo backward -> dctx */
        memset(w->dctx, 0, (size_t)T * (size_t)D * sizeof(float));
        for (int t = 0; t < T; t++) {
            const float *dxm = w->dx_b + t * D;
            const float *ct  = w->ctx[l] + t * D;
            float *dct       = w->dctx + t * D;
            for (int r = 0; r < D; r++) {
                float d = dxm[r];
                b_axpy(gm.Wo[l] + r * D, ct, d, D);
                b_axpy(dct, m->Wo[l] + r * D, d, D);
            }
        }

        /* 3. Causal Self-Attention backward -> dq, dk, dv */
        memset(w->dq, 0, (size_t)T * (size_t)D * sizeof(float));
        memset(w->dk, 0, (size_t)T * (size_t)D * sizeof(float));
        memset(w->dv, 0, (size_t)T * (size_t)D * sizeof(float));

        for (int h = 0; h < nh; h++) {
            const float *att_h = w->att[l] + (size_t)h * (size_t)T * (size_t)T;
            for (int t = 0; t < T; t++) {
                const float *arow = att_h + t * T;
                const float *dcth = w->dctx + t * D + h * hd;
                const float *qth  = w->q[l] + t * D + h * hd;
                float *dqth       = w->dq + t * D + h * hd;

                float datt[256];
                float dot_da = 0.0f;
                for (int s = 0; s <= t; s++) {
                    float da = b_dot(dcth, w->v[l] + s * D + h * hd, hd);
                    datt[s] = da;
                    dot_da += arow[s] * da;
                    b_axpy(w->dv + s * D + h * hd, dcth, arow[s], hd);
                }
                for (int s = 0; s <= t; s++) {
                    float ds = arow[s] * (datt[s] - dot_da) * inv_sq;
                    b_axpy(dqth, w->k[l] + s * D + h * hd, ds, hd);
                    b_axpy(w->dk + s * D + h * hd, qth, ds, hd);
                }
            }
        }

        /* 4. Inverse RoPE + QKV projections + RMSNorm1 + residual -> dx_a */
        for (int t = 0; t < T; t++) {
            float *dqt = w->dq + t * D;
            float *dkt = w->dk + t * D;
            float *dvt = w->dv + t * D;
            apply_rope(dqt, nh, hd, t, 1);
            apply_rope(dkt, nh, hd, t, 1);

            const float *xn = w->xn1[l] + t * D;
            float dxn1[512];
            memset(dxn1, 0, (size_t)D * sizeof(float));
            for (int r = 0; r < D; r++) {
                b_axpy(gm.Wq[l] + r * D, xn, dqt[r], D);
                b_axpy(gm.Wk[l] + r * D, xn, dkt[r], D);
                b_axpy(gm.Wv[l] + r * D, xn, dvt[r], D);
                b_axpy(dxn1, m->Wq[l] + r * D, dqt[r], D);
                b_axpy(dxn1, m->Wk[l] + r * D, dkt[r], D);
                b_axpy(dxn1, m->Wv[l] + r * D, dvt[r], D);
            }
            float dx_in[512];
            hope_rmsnorm_bwd_f(w->x_in[l] + t * D, m->rms1[l], w->inv1[l][t], dxn1, dx_in, gm.rms1[l], D);
            for (int j = 0; j < D; j++) w->dx_a[t * D + j] = w->dx_b[t * D + j] + dx_in[j];
        }
    }

    for (int t = 0; t < T; t++) {
        float *ge = gm.E + (size_t)toks[t] * (size_t)D;
        b_axpy(ge, w->dx_a + t * D, 1.0f, D);
    }
    return loss;
}

/* Incremental KV-cache inference state for Transformer (O(T) memory & O(T) time/token!) */
typedef struct {
    int L, D, n_heads, head_dim, max_T, pos;
    float *K_cache[TF_MAX_L]; /* [max_T * D] */
    float *V_cache[TF_MAX_L]; /* [max_T * D] */
    float *att_buf;           /* [max_T] */
    float *logits;            /* [V] */
} TfInferCache;

static int tf_cache_init(TfInferCache *c, const TfModel *m, int max_T) {
    memset(c, 0, sizeof(*c));
    c->L = m->L; c->D = m->D; c->n_heads = m->n_heads; c->head_dim = m->head_dim; c->max_T = max_T;
    for (int l = 0; l < m->L; l++) {
        c->K_cache[l] = (float *)malloc((size_t)max_T * (size_t)m->D * sizeof(float));
        c->V_cache[l] = (float *)malloc((size_t)max_T * (size_t)m->D * sizeof(float));
        if (!c->K_cache[l] || !c->V_cache[l]) return -1;
    }
    c->att_buf = (float *)malloc((size_t)max_T * sizeof(float));
    c->logits  = (float *)malloc((size_t)m->V * sizeof(float));
    return (!c->att_buf || !c->logits) ? -1 : 0;
}

static void tf_cache_free(TfInferCache *c) {
    for (int l = 0; l < c->L; l++) { free(c->K_cache[l]); free(c->V_cache[l]); }
    free(c->att_buf); free(c->logits);
    memset(c, 0, sizeof(*c));
}

static void tf_infer_step(const TfModel *m, TfInferCache *c, uint16_t tok) {
    const int D = m->D, L = m->L, nh = m->n_heads, hd = m->head_dim, Dff = m->D_ff, V = m->V;
    const int t = c->pos < c->max_T ? c->pos : (c->max_T - 1);
    const float inv_sq = 1.0f / sqrtf((float)hd);

    float x[512], xn[512], q[512], ctx[512], fs[1024];
    memcpy(x, m->E + (size_t)tok * (size_t)D, (size_t)D * sizeof(float));

    for (int l = 0; l < L; l++) {
        hope_rmsnorm_fwd_f(x, m->rms1[l], xn, NULL, D, 1e-6f);
        float *kt = c->K_cache[l] + (size_t)t * (size_t)D;
        float *vt = c->V_cache[l] + (size_t)t * (size_t)D;
        for (int r = 0; r < D; r++) {
            q[r]  = b_dot(m->Wq[l] + r * D, xn, D);
            kt[r] = b_dot(m->Wk[l] + r * D, xn, D);
            vt[r] = b_dot(m->Wv[l] + r * D, xn, D);
        }
        apply_rope(q,  nh, hd, t, 0);
        apply_rope(kt, nh, hd, t, 0);

        memset(ctx, 0, (size_t)D * sizeof(float));
        for (int h = 0; h < nh; h++) {
            const float *qh = q + h * hd;
            float mx = -1e30f;
            for (int s = 0; s <= t; s++) {
                float sc = b_dot(qh, c->K_cache[l] + (size_t)s * (size_t)D + h * hd, hd) * inv_sq;
                c->att_buf[s] = sc;
                if (sc > mx) mx = sc;
            }
            float sum = 0.0f;
            for (int s = 0; s <= t; s++) { c->att_buf[s] = expf(c->att_buf[s] - mx); sum += c->att_buf[s]; }
            float inv = 1.0f / (sum > 1e-30f ? sum : 1e-30f);
            float *ch = ctx + h * hd;
            for (int s = 0; s <= t; s++) {
                b_axpy(ch, c->V_cache[l] + (size_t)s * (size_t)D + h * hd, c->att_buf[s] * inv, hd);
            }
        }
        for (int r = 0; r < D; r++) x[r] += b_dot(m->Wo[l] + r * D, ctx, D);

        hope_rmsnorm_fwd_f(x, m->rms2[l], xn, NULL, D, 1e-6f);
        for (int r = 0; r < Dff; r++) {
            float a = b_dot(m->Wa[l] + r * D, xn, D);
            float b = b_dot(m->Wb[l] + r * D, xn, D);
            fs[r] = (a * hope_sigmoid_f(a)) * b;
        }
        for (int r = 0; r < D; r++) x[r] += b_dot(m->Wout[l] + r * Dff, fs, Dff);
    }

    hope_rmsnorm_fwd_f(x, m->rms_f, xn, NULL, D, 1e-6f);
    for (int v = 0; v < V; v++) c->logits[v] = b_dot(m->Wlm + (size_t)v * (size_t)D, xn, D);
    c->pos++;
}

static double tf_eval_stream(const TfModel *m, const uint16_t *tokens, size_t n_tokens,
                             int ctx_len, double *acc_out) {
    TfTrainWork w;
    tf_work_init(&w, m, ctx_len);
    double nll = 0.0;
    size_t ok = 0, cnt = 0;
    for (size_t pos = 0; pos + (size_t)ctx_len + 1 < n_tokens; pos += (size_t)ctx_len) {
        nll += tf_fwd_bwd_seq(m, &w, tokens + pos, tokens + pos + 1, ctx_len, 0.0f, 0.0f, NULL);
        for (int t = 0; t < ctx_len; t++) {
            const float *pt = w.probs + (size_t)t * (size_t)m->V;
            int best = 0;
            for (int v = 1; v < m->V; v++) if (pt[v] > pt[best]) best = v;
            if (best == (int)tokens[pos + (size_t)t + 1]) ok++;
            cnt++;
        }
    }
    tf_work_free(&w);
    if (acc_out) *acc_out = 100.0 * (double)ok / (double)(cnt > 0 ? cnt : 1);
    return exp(nll / (double)(cnt > 0 ? cnt : 1));
}

static size_t tf_generate(const TfModel *m, const uint16_t *pids, size_t plen,
                          uint16_t *gids, size_t max_new) {
    TfInferCache c;
    tf_cache_init(&c, m, (int)(plen + max_new + 4));
    for (size_t i = 0; i < plen; i++) tf_infer_step(m, &c, pids[i]);
    for (size_t t = 0; t < max_new; t++) {
        int best = 0;
        for (int v = 1; v < m->V; v++) if (c.logits[v] > c.logits[best]) best = v;
        gids[t] = (uint16_t)best;
        tf_infer_step(m, &c, gids[t]);
    }
    tf_cache_free(&c);
    return max_new;
}

/* Verify Transformer BPTT baseline has zero bugs before the duel! */
static int verify_tf_grad(void) {
    TfModel m;
    tf_init(&m, 16, 16, 2, 2, 24, 12345ULL);
    TfTrainWork w;
    tf_work_init(&w, &m, 6);
    uint16_t toks[6] = { 1, 5, 3, 7, 2, 9 };
    uint16_t tgts[6] = { 5, 3, 7, 2, 9, 4 };
    float *g = (float *)calloc(m.num_params, sizeof(float));
    tf_fwd_bwd_seq(&m, &w, toks, tgts, 6, 1.0f, 0.0f, g);

    HopeRng rng; hope_rng_seed(&rng, 999ULL);
    double max_err = 0.0;
    const float eps = 2e-3f;
    for (int k = 0; k < 24; k++) {
        size_t idx = (size_t)(hope_rng_next_u64(&rng) % m.num_params);
        float orig = m.param_buf[idx];
        m.param_buf[idx] = orig + eps;
        double lp = tf_fwd_bwd_seq(&m, &w, toks, tgts, 6, 0.0f, 0.0f, NULL);
        m.param_buf[idx] = orig - eps;
        double lm = tf_fwd_bwd_seq(&m, &w, toks, tgts, 6, 0.0f, 0.0f, NULL);
        m.param_buf[idx] = orig;
        double num = (lp - lm) / (2.0 * (double)eps);
        double err = fabs((double)g[idx] - num);
        if (err > max_err) max_err = err;
    }
    printf("[Sanity] Transformer BPTT grad check (24 random params): max_err=%.3e -> %s\n",
           max_err, max_err < 1e-3 ? "PASS" : "FAIL");
    free(g); tf_work_free(&w); tf_free(&m);
    return max_err < 1e-3;
}

static uint8_t *read_file_all(const char *path, size_t *len_out) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    fseek(fp, 0, SEEK_END); long sz = ftell(fp); fseek(fp, 0, SEEK_SET);
    uint8_t *b = (uint8_t *)malloc((size_t)sz + 1U);
    size_t rd = fread(b, 1, (size_t)sz, fp);
    b[rd] = 0; fclose(fp); *len_out = rd;
    return b;
}

static void print_clean(const uint8_t *s, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (s[i] == '\n') printf("\\n");
        else if (s[i] >= 32 && s[i] < 127) putchar((int)s[i]);
    }
}

int main(void) {
    printf("=== MILESTONE 2 HEAD-TO-HEAD BENCHMARK: HOPE (L=4 BPTT-FREE) vs TRANSFORMER (L=4 BPTT) ===\n");
    fflush(stdout);

    if (!verify_tf_grad()) return 1;

    /* 1. Load real English + Python dataset & train BPE v2 (V = 1,024) */
    size_t tr_bytes = 0, va_bytes = 0;
    uint8_t *tr_raw = read_file_all("data/real_train.txt", &tr_bytes);
    uint8_t *va_raw = read_file_all("data/real_val.txt",   &va_bytes);
    if (!tr_raw || !va_raw) {
        fprintf(stderr, "[ERROR] Run python scripts/prepare_real_data.py first.\n");
        return 1;
    }

    const int V = 1024;
    BpeTokenizer bpe;
    double tb0 = hope_time_sec();
    bpe_train(&bpe, tr_raw, tr_bytes, V);
    double tb_train = hope_time_sec() - tb0;

    uint16_t *tr_ids = (uint16_t *)malloc(tr_bytes * sizeof(uint16_t));
    uint16_t *va_ids = (uint16_t *)malloc(va_bytes * sizeof(uint16_t));
    double te0 = hope_time_sec();
    size_t n_tr = bpe_encode(&bpe, tr_raw, tr_bytes, tr_ids, tr_bytes);
    size_t n_va = bpe_encode(&bpe, va_raw, va_bytes, va_ids, va_bytes);
    double tb_enc = hope_time_sec() - te0;

    /* Exact lossless roundtrip verification on entire 275 KB real_val.txt */
    uint8_t *dec_chk = (uint8_t *)malloc(va_bytes + 16U);
    size_t dn = bpe_decode(&bpe, va_ids, n_va, dec_chk, va_bytes + 16U);
    int bpe_ok = (dn == va_bytes && memcmp(dec_chk, va_raw, va_bytes) == 0);
    free(dec_chk);
    printf("[BPE v2] V=%d | train=%.2fs | encode=%.3fs | real_train=%zu B (%zu toks, %.2f ch/tok) | real_val=%zu B (%zu toks) | roundtrip=%s\n",
           bpe.vocab_size, tb_train, tb_enc, tr_bytes, n_tr, (double)tr_bytes / (double)n_tr,
           va_bytes, n_va, bpe_ok ? "EXACT PASS" : "FAIL");
    if (!bpe_ok) return 1;
    fflush(stdout);

    /* ========================================================================
     * DUEL 1: Real English + Python Language Modeling (Matched ~1.4M Params, Equal 120s CPU Budget)
     * ======================================================================== */
    const int BATCH = 16;
    const int CHUNK = 64;
    const double BUDGET_SEC = 120.0;
    size_t n_chunks = (n_tr - 1) / (size_t)CHUNK;
    size_t *order = (size_t *)malloc(n_chunks * sizeof(size_t));
    for (size_t i = 0; i < n_chunks; i++) order[i] = i;

    /* --- 1A. Train HOPE (L=4, n_groups=4, D=128, H=128, D_ff=256, V=1024 + 65K PKM) --- */
    HopeConfig hcfg;
    memset(&hcfg, 0, sizeof(hcfg));
    hcfg.vocab_size = V; hcfg.d_model = 128; hcfg.h_dim = 128; hcfg.d_ff = 256;
    hcfg.n_layers = 4; hcfg.n_groups = 4;
    hcfg.pkm_tau = 0.05f; hcfg.pkm_clip = 12.0f; hcfg.pkm_lr = 2.2f; hcfg.pkm_active_wd = 8e-3f;
    hcfg.seed = 20260401ULL;

    HopeModel hope;
    hope_model_init(&hope, &hcfg);
    hope.bpe = bpe;
    size_t hope_core_p = hope_model_core_params(&hope);
    printf("\n--- DUEL 1A: Training HOPE (L=4, n_groups=4, core_params=%zu, ZERO BPTT) ---\n", hope_core_p);
    fflush(stdout);

    HopeState h_st[16];
    HopeGrad  h_gr[16], h_tot;
    HopeOpt   h_opt;
    hope_grad_init(&h_tot, &hope);
    hope_opt_init(&h_opt, &hope);
    for (int b = 0; b < BATCH; b++) { hope_state_init(&h_st[b], &hope); hope_grad_init(&h_gr[b], &hope); }

    HopeRng srng; hope_rng_seed(&srng, 555ULL);
    for (size_t i = n_chunks - 1; i > 0; i--) {
        size_t j = (size_t)(hope_rng_next_u64(&srng) % (uint64_t)(i + 1));
        size_t t = order[i]; order[i] = order[j]; order[j] = t;
    }

    double th0 = hope_time_sec();
    size_t h_steps = 0, h_toks = 0;
    size_t max_batches = n_chunks / (size_t)BATCH;
    for (size_t sb = 0; sb < max_batches; sb++) {
        double elapsed = hope_time_sec() - th0;
        if (elapsed >= BUDGET_SEC) break;
        float prog = (float)(elapsed / BUDGET_SEC);
        float lr_now = 0.0005f + 0.5f * (0.004f - 0.0005f) * (1.0f + cosf(3.14159265f * prog));
        float gscale = 1.0f / (float)(BATCH * CHUNK);
        size_t offs[16];
        for (int b = 0; b < BATCH; b++) {
            offs[b] = order[sb * (size_t)BATCH + (size_t)b] * (size_t)CHUNK;
            hope_state_reset(&h_st[b]);
            hope_grad_zero(&h_gr[b]);
        }
        #pragma omp parallel
        {
            for (int t = 0; t < CHUNK; t++) {
                int b;
                #pragma omp for schedule(static)
                for (b = 0; b < BATCH; b++) {
                    size_t pos = offs[b] + (size_t)t;
                    hope_forward_step(&hope, &h_st[b], tr_ids[pos], true);
                    hope_backward_step(&hope, &h_st[b], tr_ids[pos], tr_ids[pos + 1], gscale, 0.02f, &h_gr[b]);
                }
                #pragma omp single
                {
                    for (int bb = 0; bb < BATCH; bb++) {
                        hope_pkm_update(&hope, &h_st[bb], tr_ids[offs[bb] + (size_t)t + 1]);
                    }
                }
            }
        }
        hope_grad_zero(&h_tot);
        for (int b = 0; b < BATCH; b++) hope_grad_accum(&h_tot, &h_gr[b]);
        hope_adamw_step(&hope, &h_tot, &h_opt, lr_now, 1e-4f, 1.0f);
        h_steps++; h_toks += (size_t)(BATCH * CHUNK);
    }
    double h_tr_sec = hope_time_sec() - th0;

    /* Evaluate on first 20,000 unseen real_val tokens for crisp speed */
    size_t eval_n = n_va < 20000 ? n_va : 20000;
    double h_uppl0 = 0, h_uacc0 = 0, h_cppl0 = 0, h_cacc0 = 0;
    int h_nans = 0;
    hope_eval_stream(&hope, va_ids, eval_n, &h_uppl0, &h_uacc0, &h_cppl0, &h_cacc0, &h_nans);
    printf("  HOPE trained %zu toks (%zu steps) in %.1fs (%.1f tok/s) | unseen real_val: unified_ppl=%.2f (acc=%.2f%%) | core_ppl=%.2f (acc=%.2f%%) | nans=%d\n",
           h_toks, h_steps, h_tr_sec, (double)h_toks / h_tr_sec, h_uppl0, h_uacc0, h_cppl0, h_cacc0, h_nans);
    fflush(stdout);

    /* --- 1B. Train TRANSFORMER (L=4, n_heads=4, D=160, D_ff=320, V=1024, FULL BPTT) --- */
    TfModel tf;
    tf_init(&tf, V, 160, 4, 4, 320, 20260401ULL);
    printf("\n--- DUEL 1B: Training TRANSFORMER (L=4, RoPE, params=%zu, FULL BPTT) ---\n", tf.num_params);
    fflush(stdout);

    TfTrainWork tf_w[16];
    float *tf_g[16];
    for (int b = 0; b < BATCH; b++) {
        tf_work_init(&tf_w[b], &tf, CHUNK);
        tf_g[b] = (float *)calloc(tf.num_params, sizeof(float));
    }
    float *tf_gtot = (float *)calloc(tf.num_params, sizeof(float));
    float *tf_m    = (float *)calloc(tf.num_params, sizeof(float));
    float *tf_v    = (float *)calloc(tf.num_params, sizeof(float));

    double tt0 = hope_time_sec();
    size_t t_steps = 0, t_toks = 0;
    for (size_t sb = 0; sb < max_batches; sb++) {
        double elapsed = hope_time_sec() - tt0;
        if (elapsed >= BUDGET_SEC) break;
        float prog = (float)(elapsed / BUDGET_SEC);
        float lr_now = 0.0005f + 0.5f * (0.004f - 0.0005f) * (1.0f + cosf(3.14159265f * prog));
        float gscale = 1.0f / (float)(BATCH * CHUNK);

        int b;
        #pragma omp parallel for schedule(static)
        for (b = 0; b < BATCH; b++) {
            size_t off = order[sb * (size_t)BATCH + (size_t)b] * (size_t)CHUNK;
            memset(tf_g[b], 0, tf.num_params * sizeof(float));
            tf_fwd_bwd_seq(&tf, &tf_w[b], tr_ids + off, tr_ids + off + 1, CHUNK, gscale, 0.02f, tf_g[b]);
        }

        memset(tf_gtot, 0, tf.num_params * sizeof(float));
        for (int bb = 0; bb < BATCH; bb++) b_axpy(tf_gtot, tf_g[bb], 1.0f, (int)tf.num_params);

        t_steps++;
        HopeAdamWConfig acfg = { lr_now, 0.9f, 0.999f, 1e-8f, 1e-4f, 1.0f, (uint64_t)t_steps };
        hope_adamw_step_f(tf.param_buf, tf_gtot, tf_m, tf_v, tf.num_params, &acfg, true);
        t_toks += (size_t)(BATCH * CHUNK);
    }
    double t_tr_sec = hope_time_sec() - tt0;

    double tf_acc0 = 0;
    double tf_ppl0 = tf_eval_stream(&tf, va_ids, eval_n, CHUNK, &tf_acc0);
    printf("  TRANSFORMER trained %zu toks (%zu steps) in %.1fs (%.1f tok/s) | unseen real_val: ppl=%.2f (acc=%.2f%%)\n",
           t_toks, t_steps, t_tr_sec, (double)t_toks / t_tr_sec, tf_ppl0, tf_acc0);

    /* Sample completions on real unseen prompts */
    const char *demo_prompts[2] = { "Once upon a time, the", "def parse_line(text," };
    printf("\n[Duel 1 Sample Completions on Real Unseen Prompts]\n");
    for (int pi = 0; pi < 2; pi++) {
        uint16_t pid[64], gid[40]; uint8_t dec[256];
        size_t pl = bpe_encode(&bpe, (const uint8_t *)demo_prompts[pi], strlen(demo_prompts[pi]), pid, 64);
        size_t gl = hope_generate(&hope, &h_st[0], pid, pl, gid, 36, 0.0f, NULL);
        size_t dl = bpe_decode(&bpe, gid, gl, dec, 255);
        printf("  HOPE        \"%s\" -> \"", demo_prompts[pi]); print_clean(dec, dl); printf("\"\n");
        gl = tf_generate(&tf, pid, pl, gid, 36);
        dl = bpe_decode(&bpe, gid, gl, dec, 255);
        printf("  TRANSFORMER \"%s\" -> \"", demo_prompts[pi]); print_clean(dec, dl); printf("\"\n");
    }
    fflush(stdout);

    /* ========================================================================
     * DUEL 2: Live Zero-Replay Fact Learning (50 Facts) + Revision (10 Facts)
     * ======================================================================== */
    printf("\n--- DUEL 2: Live Zero-Replay 50-Fact Injection + 10-Fact Revision ---\n");
    const char *entities[50] = {
        "Zephyr", "Cobalt", "Vesper", "Kestrel", "Orchid", "Quartz", "Nautilus", "Falcon", "Saffron", "Tundra",
        "Beryl", "Cinder", "Drifter", "Ember", "Fjord", "Geyser", "Harbor", "Indigo", "Jasper", "Kelp",
        "Lantern", "Mirage", "Nebula", "Onyx", "Prism", "Quiver", "Raptor", "Solstice", "Topaz", "Umbra",
        "Vortex", "Willow", "Xenon", "Yarrow", "Zenith", "Albatross", "Basalt", "Canyon", "Dune", "Eclipse",
        "Flint", "Glacier", "Horizon", "Ivory", "Juniper", "Kodiak", "Lagoon", "Monolith", "Nimbus", "Obsidian"
    };
    const char *t_init[50] = {
        "amber", "oslo", "cyan", "lima", "gold", "rome", "jade", "bern", "ruby", "kobe",
        "mint", "kiev", "plum", "lyon", "teal", "doha", "rose", "riga", "sage", "baku",
        "blue", "york", "gray", "peru", "lime", "fiji", "rust", "mali", "sand", "cuba",
        "pink", "oman", "navy", "toba", "pine", "bari", "snow", "nice", "clay", "pisa",
        "opal", "boon", "dusk", "hilo", "fern", "lugo", "moss", "giza", "ashy", "troy"
    };
    const char *t_rev[10] = {
        "violet", "tokyo", "bronze", "cairo", "silver", "paris", "coral", "seoul", "ivory", "milan"
    };

    /* 2A. HOPE live zero-replay */
    char fbuf[128]; uint16_t fids[128];
    double tl_h0 = hope_time_sec();
    for (int i = 0; i < 50; i++) {
        int n = snprintf(fbuf, sizeof(fbuf), "Fact: %s is %s\n", entities[i], t_init[i]);
        size_t fl = bpe_encode(&bpe, (const uint8_t *)fbuf, (size_t)n, fids, 128);
        for (int e = 0; e < 5; e++) hope_live_learn_stream(&hope, &h_st[0], &h_gr[0], &h_opt, fids, fl, 0.0002f);
    }
    for (int i = 0; i < 10; i++) {
        int n = snprintf(fbuf, sizeof(fbuf), "Fact: %s is %s\n", entities[i], t_rev[i]);
        size_t fl = bpe_encode(&bpe, (const uint8_t *)fbuf, (size_t)n, fids, 128);
        for (int e = 0; e < 5; e++) hope_live_learn_stream(&hope, &h_st[0], &h_gr[0], &h_opt, fids, fl, 0.0002f);
    }
    double tl_h = hope_time_sec() - tl_h0;

    int h_ret = 0, h_rev = 0;
    for (int i = 0; i < 50; i++) {
        const char *exp = (i < 10) ? t_rev[i] : t_init[i];
        int pn = snprintf(fbuf, sizeof(fbuf), "Fact: %s is", entities[i]);
        char ebuf[64]; int en = snprintf(ebuf, sizeof(ebuf), " %s\n", exp);
        uint16_t pid[64], gid[16]; uint8_t dec[64];
        size_t pl = bpe_encode(&bpe, (const uint8_t *)fbuf, (size_t)pn, pid, 64);
        size_t gl = hope_generate(&hope, &h_st[0], pid, pl, gid, 12, 0.0f, NULL);
        size_t dl = bpe_decode(&bpe, gid, gl, dec, 63); dec[dl] = 0;
        int ok = (dl >= (size_t)en && memcmp(dec, ebuf, (size_t)en) == 0);
        if (i < 10) h_rev += ok; else h_ret += ok;
    }
    double h_uppl1 = 0, h_uacc1 = 0;
    hope_eval_stream(&hope, va_ids, eval_n, &h_uppl1, &h_uacc1, NULL, NULL, NULL);
    printf("  HOPE (zero replay, %.2fs)        : retained=%2d/40 (%5.1f%%) | revised=%2d/10 (%5.1f%%) | real_val_ppl %.2f -> %.2f (drift %+.2f%%)\n",
           tl_h, h_ret, 100.0*h_ret/40.0, h_rev, 100.0*h_rev/10.0, h_uppl0, h_uppl1, 100.0*(h_uppl1 - h_uppl0)/h_uppl0);

    /* 2B. TRANSFORMER live zero-replay (test BOTH safe lr=0.0001 and aggressive lr=0.002!) */
    float *tf_backup = (float *)malloc(tf.num_params * sizeof(float));
    memcpy(tf_backup, tf.param_buf, tf.num_params * sizeof(float));
    float tf_lrs[2] = { 0.0001f, 0.002f };
    const char *tf_tags[2] = { "safe lr=1e-4", "aggr lr=2e-3" };

    for (int ti = 0; ti < 2; ti++) {
        memcpy(tf.param_buf, tf_backup, tf.num_params * sizeof(float));
        memset(tf_m, 0, tf.num_params * sizeof(float));
        memset(tf_v, 0, tf.num_params * sizeof(float));
        uint64_t lstep = 0;
        double tl_t0 = hope_time_sec();

        for (int i = 0; i < 50; i++) {
            int n = snprintf(fbuf, sizeof(fbuf), "Fact: %s is %s\n", entities[i], t_init[i]);
            size_t fl = bpe_encode(&bpe, (const uint8_t *)fbuf, (size_t)n, fids, 128);
            for (int e = 0; e < 5; e++) {
                memset(tf_gtot, 0, tf.num_params * sizeof(float));
                tf_fwd_bwd_seq(&tf, &tf_w[0], fids, fids + 1, (int)(fl - 1), 1.0f / (float)(fl - 1), 0.0f, tf_gtot);
                lstep++;
                HopeAdamWConfig acfg = { tf_lrs[ti], 0.9f, 0.999f, 1e-8f, 0.0f, 1.0f, lstep };
                hope_adamw_step_f(tf.param_buf, tf_gtot, tf_m, tf_v, tf.num_params, &acfg, false);
            }
        }
        for (int i = 0; i < 10; i++) {
            int n = snprintf(fbuf, sizeof(fbuf), "Fact: %s is %s\n", entities[i], t_rev[i]);
            size_t fl = bpe_encode(&bpe, (const uint8_t *)fbuf, (size_t)n, fids, 128);
            for (int e = 0; e < 5; e++) {
                memset(tf_gtot, 0, tf.num_params * sizeof(float));
                tf_fwd_bwd_seq(&tf, &tf_w[0], fids, fids + 1, (int)(fl - 1), 1.0f / (float)(fl - 1), 0.0f, tf_gtot);
                lstep++;
                HopeAdamWConfig acfg = { tf_lrs[ti], 0.9f, 0.999f, 1e-8f, 0.0f, 1.0f, lstep };
                hope_adamw_step_f(tf.param_buf, tf_gtot, tf_m, tf_v, tf.num_params, &acfg, false);
            }
        }
        double tl_t = hope_time_sec() - tl_t0;
        int tf_ret_ok = 0, tf_rev_ok = 0;
        for (int i = 0; i < 50; i++) {
            const char *exp = (i < 10) ? t_rev[i] : t_init[i];
            int pn = snprintf(fbuf, sizeof(fbuf), "Fact: %s is", entities[i]);
            char ebuf[64]; int en = snprintf(ebuf, sizeof(ebuf), " %s\n", exp);
            uint16_t pid[64], gid[16]; uint8_t dec[64];
            size_t pl = bpe_encode(&bpe, (const uint8_t *)fbuf, (size_t)pn, pid, 64);
            size_t gl = tf_generate(&tf, pid, pl, gid, 12);
            size_t dl = bpe_decode(&bpe, gid, gl, dec, 63); dec[dl] = 0;
            int ok = (dl >= (size_t)en && memcmp(dec, ebuf, (size_t)en) == 0);
            if (i < 10) tf_rev_ok += ok; else tf_ret_ok += ok;
        }
        double tf_ppl1 = tf_eval_stream(&tf, va_ids, eval_n, CHUNK, NULL);
        printf("  TRANSFORMER (%s, %.2fs): retained=%2d/40 (%5.1f%%) | revised=%2d/10 (%5.1f%%) | real_val_ppl %.2f -> %.2f (drift %+.2f%%)\n",
               tf_tags[ti], tl_t, tf_ret_ok, 100.0*tf_ret_ok/40.0, tf_rev_ok, 100.0*tf_rev_ok/10.0, tf_ppl0, tf_ppl1, 100.0*(tf_ppl1 - tf_ppl0)/tf_ppl0);
    }
    free(tf_backup);
    fflush(stdout);

    /* ========================================================================
     * DUEL 3: Long-Context CPU Speed & State/KV-Cache RAM Scaling (O(1) vs O(T))
     * ======================================================================== */
    printf("\n--- DUEL 3: Long-Context Single-Thread CPU Speed & Context RAM (O(1) vs O(T)) ---\n");
    int ctx_lens[4] = { 512, 4096, 16384, 65536 };
    const int MEAS_TOKS = 128;

    /* Hope O(1) recurrent state bytes (excluding weights, pure runtime context state) */
    double hope_ctx_mb = (double)(hope.n_layers * hope.cfg.h_dim * 2 * sizeof(float)) / (1024.0 * 1024.0);

    for (int ci = 0; ci < 4; ci++) {
        int T_ctx = ctx_lens[ci];

        /* Measure Hope at position T_ctx (constant O(1) time regardless of T_ctx!) */
        hope_state_reset(&h_st[0]);
        /* Warm state */
        for (int t = 0; t < 64; t++) hope_forward_step(&hope, &h_st[0], va_ids[t], false);
        double th_c0 = hope_time_sec();
        for (int t = 0; t < MEAS_TOKS; t++) {
            hope_forward_step(&hope, &h_st[0], va_ids[(size_t)(t + 64) % n_va], false);
        }
        double h_tps = (double)MEAS_TOKS / (hope_time_sec() - th_c0);

        /* Measure Transformer with real KV-cache filled to T_ctx */
        TfInferCache cache;
        tf_cache_init(&cache, &tf, T_ctx + MEAS_TOKS);
        double tf_kv_mb = (double)(2ULL * (size_t)tf.L * (size_t)T_ctx * (size_t)tf.D * sizeof(float)) / (1024.0 * 1024.0);
        /* Pre-fill KV cache arrays cleanly to position T_ctx without waiting minutes for 65K quadratic fill */
        for (int l = 0; l < tf.L; l++) {
            for (int t = 0; t < T_ctx; t++) {
                float *kr = cache.K_cache[l] + (size_t)t * (size_t)tf.D;
                float *vr = cache.V_cache[l] + (size_t)t * (size_t)tf.D;
                for (int d = 0; d < tf.D; d++) { kr[d] = 0.05f; vr[d] = 0.05f; }
            }
        }
        cache.pos = T_ctx;
        double tt_c0 = hope_time_sec();
        int tf_meas = (T_ctx >= 65536) ? 16 : MEAS_TOKS;
        for (int t = 0; t < tf_meas; t++) {
            tf_infer_step(&tf, &cache, va_ids[(size_t)t % n_va]);
        }
        double t_tps = (double)tf_meas / (hope_time_sec() - tt_c0);
        tf_cache_free(&cache);

        printf("  ctx=%5d toks | HOPE: %7.1f tok/s (ctx_RAM=%.4f MB) | TRANSFORMER: %7.1f tok/s (KV_RAM=%6.2f MB) | Speedup: %.2fx\n",
               T_ctx, h_tps, hope_ctx_mb, t_tps, tf_kv_mb, h_tps / (t_tps > 1e-6 ? t_tps : 1e-6));
        fflush(stdout);
    }

    printf("\nPeak Process RAM (both models + 268MB PKM + BPTT buffers): %.2f MB\n", hope_peak_rss_mb());

    for (int b = 0; b < BATCH; b++) {
        hope_state_free(&h_st[b]); hope_grad_free(&h_gr[b]);
        tf_work_free(&tf_w[b]); free(tf_g[b]);
    }
    hope_grad_free(&h_tot); hope_opt_free(&h_opt); hope_model_free(&hope);
    free(tf_gtot); free(tf_m); free(tf_v); tf_free(&tf);
    free(order); free(tr_ids); free(va_ids); free(tr_raw); free(va_raw);
    return 0;
}
