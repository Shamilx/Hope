#include "hope/rtrl.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#  define HOPE_USE_SSE2 1
#  include <emmintrin.h>
#else
#  define HOPE_USE_SSE2 0
#endif

#if HOPE_USE_SSE2
static inline float hope_hsum_sse2(__m128 v) {
    __m128 shuf = _mm_shuffle_ps(v, v, _MM_SHUFFLE(2, 3, 0, 1));
    __m128 sums = _mm_add_ps(v, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}

static inline float hope_dot_f(const float *a, const float *b, int n) {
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
    float s = hope_hsum_sse2(acc0);
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}

static inline void hope_axpy_f(float *dst, const float *src, float alpha, int n) {
    __m128 va = _mm_set1_ps(alpha);
    int i = 0;
    for (; i + 3 < n; i += 4) {
        __m128 vd = _mm_loadu_ps(dst + i);
        __m128 vs = _mm_loadu_ps(src + i);
        _mm_storeu_ps(dst + i, _mm_add_ps(vd, _mm_mul_ps(va, vs)));
    }
    for (; i < n; i++) dst[i] += alpha * src[i];
}
#else
static inline float hope_dot_f(const float *a, const float *b, int n) {
    float s = 0.0f;
    for (int i = 0; i < n; i++) s += a[i] * b[i];
    return s;
}

static inline void hope_axpy_f(float *dst, const float *src, float alpha, int n) {
    for (int i = 0; i < n; i++) dst[i] += alpha * src[i];
}
#endif

static inline int rtrl_effective_groups(const RtrlLayerConfig *cfg) {
    int g = cfg->n_groups;
    if (g <= 1) return 1;
    if ((cfg->d_in % g) != 0 || (cfg->h_dim % g) != 0) return 1;
    return g;
}

static inline int rtrl_effective_conv_k(const RtrlLayerConfig *cfg) {
    int k = cfg->conv_k;
    if (k <= 0) return 0;
    if (k > HOPE_MAX_CONV_K) k = HOPE_MAX_CONV_K;
    return k;
}

/* Helper: layout offsets inside the contiguous parameter/gradient buffer */
typedef struct {
    size_t off_rms;
    size_t off_Wconv, off_bconv;
    size_t off_Wg,  off_bg;
    size_t off_Wi,  off_bi;
    size_t off_Ww,  off_bw;
    size_t off_Ure, off_bre;
    size_t off_Uim, off_bim;
    size_t off_Wa,  off_ba;
    size_t off_Wb,  off_bb;
    size_t off_Wout, off_bout;
    size_t off_Wskip;
    size_t total;
} RtrlLayout;

static RtrlLayout rtrl_compute_layout(const RtrlLayerConfig *cfg) {
    RtrlLayout L;
    memset(&L, 0, sizeof(L));
    int ng       = rtrl_effective_groups(cfg);
    int ck       = rtrl_effective_conv_k(cfg);
    size_t D     = (size_t)cfg->d_in;
    size_t Dg    = (size_t)(cfg->d_in / ng);
    size_t H     = (size_t)cfg->h_dim;
    size_t Dh    = 2U * H;
    size_t Dff   = (size_t)cfg->d_ff;
    size_t Dout  = (size_t)cfg->d_out;
    size_t p = 0;

    L.off_rms   = p; if (cfg->use_rmsnorm) p += D;
    L.off_Wconv = p; if (ck > 0) p += D * (size_t)ck;
    L.off_bconv = p; if (ck > 0) p += D;
    L.off_Wg    = p; p += H * Dg;
    L.off_bg    = p; p += H;
    L.off_Wi    = p; p += H * Dg;
    L.off_bi    = p; p += H;
    L.off_Ww    = p; p += H * Dg;
    L.off_bw    = p; p += H;
    L.off_Ure   = p; p += H * Dg;
    L.off_bre   = p; p += H;
    L.off_Uim   = p; p += H * Dg;
    L.off_bim   = p; p += H;
    L.off_Wa    = p; p += Dff * Dh;
    L.off_ba    = p; p += Dff;
    L.off_Wb    = p; p += Dff * Dh;
    L.off_bb    = p; p += Dff;
    L.off_Wout  = p; p += Dout * Dff;
    L.off_bout  = p; p += Dout;
    L.off_Wskip = p; p += Dout * Dh;
    L.total     = p;
    return L;
}

static void rtrl_bind_pointers(RtrlLayer *layer, const RtrlLayout *L) {
    float *b = layer->param_buf;
    int ck = rtrl_effective_conv_k(&layer->cfg);
    layer->rms_scale = layer->cfg.use_rmsnorm ? (b + L->off_rms) : NULL;
    layer->W_conv    = (ck > 0) ? (b + L->off_Wconv) : NULL;
    layer->b_conv    = (ck > 0) ? (b + L->off_bconv) : NULL;
    layer->W_g    = b + L->off_Wg;    layer->b_g   = b + L->off_bg;
    layer->W_i    = b + L->off_Wi;    layer->b_i   = b + L->off_bi;
    layer->W_w    = b + L->off_Ww;    layer->b_w   = b + L->off_bw;
    layer->U_re   = b + L->off_Ure;   layer->b_re  = b + L->off_bre;
    layer->U_im   = b + L->off_Uim;   layer->b_im  = b + L->off_bim;
    layer->W_a    = b + L->off_Wa;    layer->b_a   = b + L->off_ba;
    layer->W_b    = b + L->off_Wb;    layer->b_b   = b + L->off_bb;
    layer->W_out  = b + L->off_Wout;  layer->b_out = b + L->off_bout;
    layer->W_skip = b + L->off_Wskip;
}

/* Compact FP32 layout used when W_a/W_b/W_out/W_skip are quantized to Q8_0 */
static size_t rtrl_q8_fp32_count(const RtrlLayerConfig *cfg) {
    int ng = rtrl_effective_groups(cfg);
    int ck = rtrl_effective_conv_k(cfg);
    size_t D = (size_t)cfg->d_in, Dg = (size_t)(cfg->d_in / ng);
    size_t H = (size_t)cfg->h_dim, Dff = (size_t)cfg->d_ff, Dout = (size_t)cfg->d_out;
    size_t p = 0;
    if (cfg->use_rmsnorm) p += D;
    if (ck > 0) p += D * (size_t)ck + D;
    p += 5U * (H * Dg + H);
    p += Dff + Dff + Dout;
    return p;
}

static void rtrl_bind_q8_fp32_pointers(RtrlLayer *layer) {
    float *b = layer->param_buf;
    int ng = rtrl_effective_groups(&layer->cfg);
    int ck = rtrl_effective_conv_k(&layer->cfg);
    size_t D = (size_t)layer->cfg.d_in, Dg = (size_t)(layer->cfg.d_in / ng);
    size_t H = (size_t)layer->cfg.h_dim, Dff = (size_t)layer->cfg.d_ff, Dout = (size_t)layer->cfg.d_out;
    size_t p = 0;

    layer->rms_scale = layer->cfg.use_rmsnorm ? (b + p) : NULL; if (layer->cfg.use_rmsnorm) p += D;
    layer->W_conv    = (ck > 0) ? (b + p) : NULL;               if (ck > 0) p += D * (size_t)ck;
    layer->b_conv    = (ck > 0) ? (b + p) : NULL;               if (ck > 0) p += D;
    layer->W_g  = b + p; p += H * Dg; layer->b_g  = b + p; p += H;
    layer->W_i  = b + p; p += H * Dg; layer->b_i  = b + p; p += H;
    layer->W_w  = b + p; p += H * Dg; layer->b_w  = b + p; p += H;
    layer->U_re = b + p; p += H * Dg; layer->b_re = b + p; p += H;
    layer->U_im = b + p; p += H * Dg; layer->b_im = b + p; p += H;
    layer->b_a  = b + p; p += Dff;
    layer->b_b  = b + p; p += Dff;
    layer->b_out = b + p; p += Dout;
    layer->W_a = NULL; layer->W_b = NULL; layer->W_out = NULL; layer->W_skip = NULL;
}

static void fill_normal(float *dst, size_t n, float std, HopeRng *rng) {
    for (size_t i = 0; i < n; i++) {
        dst[i] = hope_rng_normal_f(rng) * std;
    }
}

int rtrl_layer_init(RtrlLayer *layer, const RtrlLayerConfig *cfg, HopeRng *rng) {
    memset(layer, 0, sizeof(*layer));
    layer->cfg = *cfg;
    layer->cfg.n_groups = rtrl_effective_groups(cfg);
    layer->cfg.conv_k   = rtrl_effective_conv_k(cfg);

    RtrlLayout L = rtrl_compute_layout(&layer->cfg);
    layer->num_params = L.total;
    layer->param_buf = (float *)calloc(L.total, sizeof(float));
    if (!layer->param_buf) return -1;
    rtrl_bind_pointers(layer, &L);

    int D    = layer->cfg.d_in;
    int Dg   = layer->cfg.d_in / layer->cfg.n_groups;
    int ck   = layer->cfg.conv_k;
    int H    = layer->cfg.h_dim;
    int Dh   = 2 * H;
    int Dff  = layer->cfg.d_ff;
    int Dout = layer->cfg.d_out;

    if (layer->rms_scale) {
        for (int j = 0; j < D; j++) layer->rms_scale[j] = 1.0f;
    }
    if (ck > 0) {
        /* Exact identity initialization: W_conv[d, 0] = 1.0, W_conv[d, 1..ck-1] = 0.0 */
        for (int j = 0; j < D; j++) {
            layer->W_conv[(size_t)j * (size_t)ck] = 1.0f;
            layer->b_conv[j] = 0.0f;
        }
    }

    float s_in  = 1.0f / sqrtf((float)Dg);
    float s_dh  = 1.0f / sqrtf((float)Dh);
    float s_dff = 1.0f / sqrtf((float)Dff);

    fill_normal(layer->W_g,    (size_t)H * (size_t)Dg,    0.5f * s_in,  rng);
    fill_normal(layer->W_i,    (size_t)H * (size_t)Dg,    0.5f * s_in,  rng);
    fill_normal(layer->W_w,    (size_t)H * (size_t)Dg,    0.05f * s_in, rng);
    fill_normal(layer->U_re,   (size_t)H * (size_t)Dg,    s_in,         rng);
    fill_normal(layer->U_im,   (size_t)H * (size_t)Dg,    s_in,         rng);

    /* Log-spaced decay initialization across [g_min, g_max] within each group */
    float g_min = cfg->g_min;
    float g_max = cfg->g_max;
    if (g_min < 0.05f) g_min = 0.05f;
    if (g_max > 0.9995f) g_max = 0.9995f;
    if (g_max < g_min) g_max = g_min;

    float log_om_min = logf(1.0f - g_max);
    float log_om_max = logf(1.0f - g_min);

    int ng = layer->cfg.n_groups;
    int h_per_g = H / ng;
    for (int k = 0; k < H; k++) {
        int lk = k % h_per_g;
        float frac = (h_per_g > 1) ? ((float)lk / (float)(h_per_g - 1)) : 0.5f;
        float om = expf(log_om_max + frac * (log_om_min - log_om_max));
        float g0 = 1.0f - om;
        if (g0 < 0.01f) g0 = 0.01f;
        if (g0 > 0.9995f) g0 = 0.9995f;
        layer->b_g[k]  = logf(g0 / (1.0f - g0));
        layer->b_i[k]  = cfg->b_i_init;
        layer->b_w[k]  = 0.0f;
        layer->b_re[k] = 0.0f;
        layer->b_im[k] = 0.0f;
    }

    fill_normal(layer->W_a,    (size_t)Dff * (size_t)Dh,  s_dh,         rng);
    fill_normal(layer->W_b,    (size_t)Dff * (size_t)Dh,  s_dh,         rng);
    fill_normal(layer->W_out,  (size_t)Dout * (size_t)Dff, 0.5f * s_dff, rng);
    fill_normal(layer->W_skip, (size_t)Dout * (size_t)Dh,  0.5f * s_dh,  rng);

    return 0;
}

void rtrl_layer_free(RtrlLayer *layer) {
    free(layer->param_buf);
    q8_matrix_free(&layer->qW_a);
    q8_matrix_free(&layer->qW_b);
    q8_matrix_free(&layer->qW_out);
    q8_matrix_free(&layer->qW_skip);
    q4_matrix_free(&layer->q4W_a);
    q4_matrix_free(&layer->q4W_b);
    q4_matrix_free(&layer->q4W_out);
    q4_matrix_free(&layer->q4W_skip);
    memset(layer, 0, sizeof(*layer));
}

static int rtrl_compact_fp32_gates(RtrlLayer *layer) {
    /* Compact FP32 param_buf to hold ONLY RMSNorm, Conv1D, RG-LRU gates, and biases (~4%) */
    const int Dff  = layer->cfg.d_ff;
    const int Dout = layer->cfg.d_out;
    size_t n_keep = rtrl_q8_fp32_count(&layer->cfg);
    float *compact = (float *)malloc(n_keep * sizeof(float));
    if (!compact) return -1;

    int ng = rtrl_effective_groups(&layer->cfg);
    int ck = rtrl_effective_conv_k(&layer->cfg);
    size_t D = (size_t)layer->cfg.d_in, Dg = (size_t)(layer->cfg.d_in / ng);
    size_t H = (size_t)layer->cfg.h_dim;
    size_t p = 0;
    if (layer->cfg.use_rmsnorm) { memcpy(compact + p, layer->rms_scale, D * sizeof(float)); p += D; }
    if (ck > 0) {
        memcpy(compact + p, layer->W_conv, D * (size_t)ck * sizeof(float)); p += D * (size_t)ck;
        memcpy(compact + p, layer->b_conv, D * sizeof(float));              p += D;
    }
    memcpy(compact + p, layer->W_g,   H * Dg * sizeof(float)); p += H * Dg;
    memcpy(compact + p, layer->b_g,   H * sizeof(float));      p += H;
    memcpy(compact + p, layer->W_i,   H * Dg * sizeof(float)); p += H * Dg;
    memcpy(compact + p, layer->b_i,   H * sizeof(float));      p += H;
    memcpy(compact + p, layer->W_w,   H * Dg * sizeof(float)); p += H * Dg;
    memcpy(compact + p, layer->b_w,   H * sizeof(float));      p += H;
    memcpy(compact + p, layer->U_re,  H * Dg * sizeof(float)); p += H * Dg;
    memcpy(compact + p, layer->b_re,  H * sizeof(float));      p += H;
    memcpy(compact + p, layer->U_im,  H * Dg * sizeof(float)); p += H * Dg;
    memcpy(compact + p, layer->b_im,  H * sizeof(float));      p += H;
    memcpy(compact + p, layer->b_a,   (size_t)Dff * sizeof(float));  p += (size_t)Dff;
    memcpy(compact + p, layer->b_b,   (size_t)Dff * sizeof(float));  p += (size_t)Dff;
    memcpy(compact + p, layer->b_out, (size_t)Dout * sizeof(float)); p += (size_t)Dout;

    free(layer->param_buf);
    layer->param_buf  = compact;
    layer->num_params = n_keep;
    rtrl_bind_q8_fp32_pointers(layer);
    return 0;
}

int rtrl_layer_quantize_q8(RtrlLayer *layer) {
    if (layer->has_q8) return 0;
    if (layer->has_q4) return -1;
    const int Dh   = 2 * layer->cfg.h_dim;
    const int Dff  = layer->cfg.d_ff;
    const int Dout = layer->cfg.d_out;

    if (q8_matrix_quantize(&layer->qW_a,    layer->W_a,    Dff,  Dh)  != 0 ||
        q8_matrix_quantize(&layer->qW_b,    layer->W_b,    Dff,  Dh)  != 0 ||
        q8_matrix_quantize(&layer->qW_out,  layer->W_out,  Dout, Dff) != 0 ||
        q8_matrix_quantize(&layer->qW_skip, layer->W_skip, Dout, Dh)  != 0) {
        q8_matrix_free(&layer->qW_a); q8_matrix_free(&layer->qW_b);
        q8_matrix_free(&layer->qW_out); q8_matrix_free(&layer->qW_skip);
        return -1;
    }

    if (rtrl_compact_fp32_gates(layer) != 0) {
        q8_matrix_free(&layer->qW_a); q8_matrix_free(&layer->qW_b);
        q8_matrix_free(&layer->qW_out); q8_matrix_free(&layer->qW_skip);
        return -1;
    }
    layer->has_q8 = true;
    return 0;
}

int rtrl_layer_quantize_q4(RtrlLayer *layer) {
    if (layer->has_q4) return 0;
    const int Dh   = 2 * layer->cfg.h_dim;
    const int Dff  = layer->cfg.d_ff;
    const int Dout = layer->cfg.d_out;

    if (layer->has_q8) {
        if (q4_matrix_from_q8(&layer->q4W_a,    &layer->qW_a)    != 0 ||
            q4_matrix_from_q8(&layer->q4W_b,    &layer->qW_b)    != 0 ||
            q4_matrix_from_q8(&layer->q4W_out,  &layer->qW_out)  != 0 ||
            q4_matrix_from_q8(&layer->q4W_skip, &layer->qW_skip) != 0) {
            q4_matrix_free(&layer->q4W_a); q4_matrix_free(&layer->q4W_b);
            q4_matrix_free(&layer->q4W_out); q4_matrix_free(&layer->q4W_skip);
            return -1;
        }
        q8_matrix_free(&layer->qW_a);
        q8_matrix_free(&layer->qW_b);
        q8_matrix_free(&layer->qW_out);
        q8_matrix_free(&layer->qW_skip);
        layer->has_q8 = false;
        layer->has_q4 = true;
        return 0;
    }

    if (q4_matrix_quantize(&layer->q4W_a,    layer->W_a,    Dff,  Dh)  != 0 ||
        q4_matrix_quantize(&layer->q4W_b,    layer->W_b,    Dff,  Dh)  != 0 ||
        q4_matrix_quantize(&layer->q4W_out,  layer->W_out,  Dout, Dff) != 0 ||
        q4_matrix_quantize(&layer->q4W_skip, layer->W_skip, Dout, Dh)  != 0) {
        q4_matrix_free(&layer->q4W_a); q4_matrix_free(&layer->q4W_b);
        q4_matrix_free(&layer->q4W_out); q4_matrix_free(&layer->q4W_skip);
        return -1;
    }

    if (rtrl_compact_fp32_gates(layer) != 0) {
        q4_matrix_free(&layer->q4W_a); q4_matrix_free(&layer->q4W_b);
        q4_matrix_free(&layer->q4W_out); q4_matrix_free(&layer->q4W_skip);
        return -1;
    }
    layer->has_q4 = true;
    return 0;
}

int rtrl_layer_save_q8(const RtrlLayer *layer, FILE *fp) {
    if (!layer->has_q8) return -1;
    int ok = 1;
    uint32_t n_fp32 = (uint32_t)layer->num_params;
    ok &= (fwrite(&n_fp32, sizeof(uint32_t), 1, fp) == 1);
    ok &= (fwrite(layer->param_buf, sizeof(float), layer->num_params, fp) == layer->num_params);
    ok &= (q8_matrix_save(&layer->qW_a,    fp) == 0);
    ok &= (q8_matrix_save(&layer->qW_b,    fp) == 0);
    ok &= (q8_matrix_save(&layer->qW_out,  fp) == 0);
    ok &= (q8_matrix_save(&layer->qW_skip, fp) == 0);
    return ok ? 0 : -1;
}

int rtrl_layer_load_q8(RtrlLayer *layer, FILE *fp) {
    uint32_t n_fp32 = 0;
    if (fread(&n_fp32, sizeof(uint32_t), 1, fp) != 1) return -1;
    size_t expect = rtrl_q8_fp32_count(&layer->cfg);
    if ((size_t)n_fp32 != expect) return -1;

    float *compact = (float *)malloc(expect * sizeof(float));
    if (!compact) return -1;
    int ok = (fread(compact, sizeof(float), expect, fp) == expect);
    if (ok) {
        free(layer->param_buf);
        layer->param_buf  = compact;
        layer->num_params = expect;
        rtrl_bind_q8_fp32_pointers(layer);
        ok &= (q8_matrix_load(&layer->qW_a,    fp) == 0);
        ok &= (q8_matrix_load(&layer->qW_b,    fp) == 0);
        ok &= (q8_matrix_load(&layer->qW_out,  fp) == 0);
        ok &= (q8_matrix_load(&layer->qW_skip, fp) == 0);
        layer->has_q8 = ok ? true : false;
        layer->has_q4 = false;
    } else {
        free(compact);
    }
    return ok ? 0 : -1;
}

int rtrl_layer_save_q4(const RtrlLayer *layer, FILE *fp) {
    if (!layer->has_q4) return -1;
    int ok = 1;
    uint32_t n_fp32 = (uint32_t)layer->num_params;
    ok &= (fwrite(&n_fp32, sizeof(uint32_t), 1, fp) == 1);
    ok &= (fwrite(layer->param_buf, sizeof(float), layer->num_params, fp) == layer->num_params);
    ok &= (q4_matrix_save(&layer->q4W_a,    fp) == 0);
    ok &= (q4_matrix_save(&layer->q4W_b,    fp) == 0);
    ok &= (q4_matrix_save(&layer->q4W_out,  fp) == 0);
    ok &= (q4_matrix_save(&layer->q4W_skip, fp) == 0);
    return ok ? 0 : -1;
}

int rtrl_layer_load_q4(RtrlLayer *layer, FILE *fp) {
    uint32_t n_fp32 = 0;
    if (fread(&n_fp32, sizeof(uint32_t), 1, fp) != 1) return -1;
    size_t expect = rtrl_q8_fp32_count(&layer->cfg);
    if ((size_t)n_fp32 != expect) return -1;

    float *compact = (float *)malloc(expect * sizeof(float));
    if (!compact) return -1;
    int ok = (fread(compact, sizeof(float), expect, fp) == expect);
    if (ok) {
        free(layer->param_buf);
        layer->param_buf  = compact;
        layer->num_params = expect;
        rtrl_bind_q8_fp32_pointers(layer);
        ok &= (q4_matrix_load(&layer->q4W_a,    fp) == 0);
        ok &= (q4_matrix_load(&layer->q4W_b,    fp) == 0);
        ok &= (q4_matrix_load(&layer->q4W_out,  fp) == 0);
        ok &= (q4_matrix_load(&layer->q4W_skip, fp) == 0);
        layer->has_q4 = ok ? true : false;
        layer->has_q8 = false;
    } else {
        free(compact);
    }
    return ok ? 0 : -1;
}

int rtrl_state_init(RtrlState *st, const RtrlLayerConfig *cfg) {
    memset(st, 0, sizeof(*st));
    int ng     = rtrl_effective_groups(cfg);
    int ck     = rtrl_effective_conv_k(cfg);
    st->d_in   = cfg->d_in;
    st->d_grp  = cfg->d_in / ng;
    st->conv_k = ck;
    st->h_dim  = cfg->h_dim;
    st->d_ff   = cfg->d_ff;
    st->d_out  = cfg->d_out;

    size_t D    = (size_t)cfg->d_in;
    size_t H    = (size_t)cfg->h_dim;
    size_t HDg  = H * (size_t)st->d_grp;
    size_t Dh   = 2U * H;
    size_t Dff  = (size_t)cfg->d_ff;
    size_t Dout = (size_t)cfg->d_out;

    st->z_re     = (float *)calloc(H, sizeof(float));
    st->z_im     = (float *)calloc(H, sizeof(float));
    if (ck > 0) {
        st->conv_hist = (float *)calloc((size_t)ck * D, sizeof(float));
        st->x_conv    = (float *)calloc(D, sizeof(float));
        if (!st->conv_hist || !st->x_conv) { rtrl_state_free(st); return -1; }
    }

    st->eg_re    = (float *)calloc(HDg, sizeof(float));
    st->eg_im    = (float *)calloc(HDg, sizeof(float));
    st->ei_re    = (float *)calloc(HDg, sizeof(float));
    st->ei_im    = (float *)calloc(HDg, sizeof(float));
    st->ew_re    = (float *)calloc(HDg, sizeof(float));
    st->ew_im    = (float *)calloc(HDg, sizeof(float));
    st->eu_re    = (float *)calloc(HDg, sizeof(float));
    st->eu_im    = (float *)calloc(HDg, sizeof(float));

    st->ebg_re   = (float *)calloc(H, sizeof(float));
    st->ebg_im   = (float *)calloc(H, sizeof(float));
    st->ebi_re   = (float *)calloc(H, sizeof(float));
    st->ebi_im   = (float *)calloc(H, sizeof(float));
    st->ebw_re   = (float *)calloc(H, sizeof(float));
    st->ebw_im   = (float *)calloc(H, sizeof(float));
    st->ebu_re   = (float *)calloc(H, sizeof(float));
    st->ebu_im   = (float *)calloc(H, sizeof(float));

    st->x_raw    = (float *)calloc(D, sizeof(float));
    st->x_norm   = (float *)calloc(D, sizeof(float));
    st->g_t      = (float *)calloc(H, sizeof(float));
    st->i_t      = (float *)calloc(H, sizeof(float));
    st->w_t      = (float *)calloc(H, sizeof(float));
    st->imm_g_re = (float *)calloc(H, sizeof(float));
    st->imm_g_im = (float *)calloc(H, sizeof(float));
    st->imm_i_re = (float *)calloc(H, sizeof(float));
    st->imm_i_im = (float *)calloc(H, sizeof(float));
    st->imm_w_re = (float *)calloc(H, sizeof(float));
    st->imm_w_im = (float *)calloc(H, sizeof(float));
    st->imm_u_re = (float *)calloc(H, sizeof(float));
    st->h_t      = (float *)calloc(Dh, sizeof(float));
    st->a_t      = (float *)calloc(Dff, sizeof(float));
    st->b_t      = (float *)calloc(Dff, sizeof(float));
    st->s_t      = (float *)calloc(Dff, sizeof(float));
    st->y_t      = (float *)calloc(Dout, sizeof(float));

    if (!st->z_re || !st->z_im || !st->eg_re || !st->eg_im ||
        !st->ei_re || !st->ei_im || !st->ew_re || !st->ew_im ||
        !st->eu_re || !st->eu_im || !st->ebg_re || !st->ebg_im ||
        !st->ebi_re || !st->ebi_im || !st->ebw_re || !st->ebw_im ||
        !st->ebu_re || !st->ebu_im || !st->x_raw || !st->x_norm ||
        !st->g_t || !st->i_t || !st->w_t || !st->imm_g_re || !st->imm_g_im ||
        !st->imm_i_re || !st->imm_i_im || !st->imm_w_re || !st->imm_w_im ||
        !st->imm_u_re || !st->h_t || !st->a_t || !st->b_t || !st->s_t || !st->y_t) {
        rtrl_state_free(st);
        return -1;
    }
    return 0;
}

void rtrl_state_reset(RtrlState *st) {
    size_t H   = (size_t)st->h_dim;
    size_t HDg = H * (size_t)st->d_grp;
    memset(st->z_re,   0, H * sizeof(float));
    memset(st->z_im,   0, H * sizeof(float));
    if (st->conv_hist && st->conv_k > 0) {
        memset(st->conv_hist, 0, (size_t)st->conv_k * (size_t)st->d_in * sizeof(float));
    }
    if (st->x_conv) {
        memset(st->x_conv, 0, (size_t)st->d_in * sizeof(float));
    }
    memset(st->eg_re,  0, HDg * sizeof(float));
    memset(st->eg_im,  0, HDg * sizeof(float));
    memset(st->ei_re,  0, HDg * sizeof(float));
    memset(st->ei_im,  0, HDg * sizeof(float));
    memset(st->ew_re,  0, HDg * sizeof(float));
    memset(st->ew_im,  0, HDg * sizeof(float));
    memset(st->eu_re,  0, HDg * sizeof(float));
    memset(st->eu_im,  0, HDg * sizeof(float));
    memset(st->ebg_re, 0, H * sizeof(float));
    memset(st->ebg_im, 0, H * sizeof(float));
    memset(st->ebi_re, 0, H * sizeof(float));
    memset(st->ebi_im, 0, H * sizeof(float));
    memset(st->ebw_re, 0, H * sizeof(float));
    memset(st->ebw_im, 0, H * sizeof(float));
    memset(st->ebu_re, 0, H * sizeof(float));
    memset(st->ebu_im, 0, H * sizeof(float));
}

void rtrl_state_free(RtrlState *st) {
    free(st->z_re);     free(st->z_im);
    free(st->conv_hist); free(st->x_conv);
    free(st->eg_re);    free(st->eg_im);
    free(st->ei_re);    free(st->ei_im);
    free(st->ew_re);    free(st->ew_im);
    free(st->eu_re);    free(st->eu_im);
    free(st->ebg_re);   free(st->ebg_im);
    free(st->ebi_re);   free(st->ebi_im);
    free(st->ebw_re);   free(st->ebw_im);
    free(st->ebu_re);   free(st->ebu_im);
    free(st->x_raw);    free(st->x_norm);
    free(st->g_t);      free(st->i_t);      free(st->w_t);
    free(st->imm_g_re); free(st->imm_g_im);
    free(st->imm_i_re); free(st->imm_i_im);
    free(st->imm_w_re); free(st->imm_w_im);
    free(st->imm_u_re);
    free(st->h_t);
    free(st->a_t);      free(st->b_t);      free(st->s_t);
    free(st->y_t);
    memset(st, 0, sizeof(*st));
}

int rtrl_grad_init(RtrlGrad *grad, const RtrlLayer *layer) {
    memset(grad, 0, sizeof(*grad));
    grad->num_params = layer->num_params;
    grad->grad_buf = (float *)calloc(layer->num_params, sizeof(float));
    if (!grad->grad_buf) return -1;
    return 0;
}

void rtrl_grad_zero(RtrlGrad *grad) {
    if (grad->grad_buf && grad->num_params > 0) {
        memset(grad->grad_buf, 0, grad->num_params * sizeof(float));
    }
}

void rtrl_grad_accum(RtrlGrad *dst, const RtrlGrad *src) {
    size_t n = dst->num_params;
    float *d = dst->grad_buf;
    const float *s = src->grad_buf;
#if HOPE_USE_SSE2
    size_t i = 0;
    for (; i + 3 < n; i += 4) {
        _mm_storeu_ps(d + i, _mm_add_ps(_mm_loadu_ps(d + i), _mm_loadu_ps(s + i)));
    }
    for (; i < n; i++) d[i] += s[i];
#else
    for (size_t i = 0; i < n; i++) d[i] += s[i];
#endif
}

void rtrl_grad_free(RtrlGrad *grad) {
    free(grad->grad_buf);
    memset(grad, 0, sizeof(*grad));
}

void rtrl_layer_forward(const RtrlLayer *layer, RtrlState *st,
                        const float *x_in, float *y_out, bool track_traces) {
    const int D    = layer->cfg.d_in;
    const int ng   = rtrl_effective_groups(&layer->cfg);
    const int ck   = rtrl_effective_conv_k(&layer->cfg);
    const int Dg   = D / ng;
    const int H    = layer->cfg.h_dim;
    const int Hpg  = H / ng;
    const int Dh   = 2 * H;
    const int Dff  = layer->cfg.d_ff;
    const int Dout = layer->cfg.d_out;

    memcpy(st->x_raw, x_in, (size_t)D * sizeof(float));
    if (layer->cfg.use_rmsnorm) {
        hope_rmsnorm_fwd_f(x_in, layer->rms_scale, st->x_norm, &st->inv_rms, D, 1e-6f);
    } else {
        memcpy(st->x_norm, x_in, (size_t)D * sizeof(float));
        st->inv_rms = 1.0f;
    }

    /* Optional short causal depthwise Conv1D (k=1..4) before RG-LRU */
    const float *x_rec = st->x_norm;
    if (ck > 0) {
        for (int c = ck - 1; c > 0; c--) {
            memcpy(st->conv_hist + (size_t)c * (size_t)D,
                   st->conv_hist + (size_t)(c - 1) * (size_t)D,
                   (size_t)D * sizeof(float));
        }
        memcpy(st->conv_hist, st->x_norm, (size_t)D * sizeof(float));
        for (int j = 0; j < D; j++) {
            float acc = layer->b_conv[j];
            const float *wc = layer->W_conv + (size_t)j * (size_t)ck;
            for (int c = 0; c < ck; c++) {
                acc += wc[c] * st->conv_hist[(size_t)c * (size_t)D + (size_t)j];
            }
            st->x_conv[j] = acc;
        }
        x_rec = st->x_conv;
    }

    /* 1. Diagonal Complex Gated Recurrence + Exact Forward Sensitivity Traces */
    for (int k = 0; k < H; k++) {
        const int grp = (ng > 1) ? (k / Hpg) : 0;
        const float *xg = x_rec + grp * Dg;
        const size_t row = (size_t)k * (size_t)Dg;

        const float *wg = layer->W_g  + row;
        const float *wi = layer->W_i  + row;
        const float *ww = layer->W_w  + row;
        const float *ur = layer->U_re + row;
        const float *ui = layer->U_im + row;

        float ag  = layer->b_g[k]  + hope_dot_f(wg, xg, Dg);
        float ai  = layer->b_i[k]  + hope_dot_f(wi, xg, Dg);
        float w   = layer->b_w[k]  + hope_dot_f(ww, xg, Dg);
        float ure = layer->b_re[k] + hope_dot_f(ur, xg, Dg);
        float uim = layer->b_im[k] + hope_dot_f(ui, xg, Dg);

        float g    = hope_sigmoid_f(ag);
        float om_g = 1.0f - g;
        float it   = hope_sigmoid_f(ai);
        float phi  = om_g * w;
        float c    = cosf(phi);
        float s    = sinf(phi);

        float z0_re = st->z_re[k];
        float z0_im = st->z_im[k];
        float p_re  = c * z0_re - s * z0_im;
        float p_im  = s * z0_re + c * z0_im;

        float g_arg = (1.0f - g) * (1.0f + g);
        if (g_arg < 1e-12f) g_arg = 1e-12f;
        float gamma = sqrtf(g_arg);

        float z1_re = g * p_re + gamma * it * ure;
        float z1_im = g * p_im + gamma * it * uim;
        st->z_re[k] = z1_re;
        st->z_im[k] = z1_im;

        st->g_t[k] = g;
        st->i_t[k] = it;
        st->w_t[k] = w;

        if (track_traces) {
            float lam_re = g * c;
            float lam_im = g * s;

            float ratio = (1.0f - g) / (1.0f + g);
            if (ratio < 0.0f) ratio = 0.0f;
            float dgamma_dag = -g * g * sqrtf(ratio);

            float g_omg = g * om_g;
            float ig_re = g_omg * (p_re + g * w * p_im) + dgamma_dag * it * ure;
            float ig_im = g_omg * (p_im - g * w * p_re) + dgamma_dag * it * uim;

            float di    = gamma * it * (1.0f - it);
            float ii_re = di * ure;
            float ii_im = di * uim;

            float iw_re = -g_omg * p_im;
            float iw_im =  g_omg * p_re;

            float iu_re = gamma * it;

            st->imm_g_re[k] = ig_re;
            st->imm_g_im[k] = ig_im;
            st->imm_i_re[k] = ii_re;
            st->imm_i_im[k] = ii_im;
            st->imm_w_re[k] = iw_re;
            st->imm_w_im[k] = iw_im;
            st->imm_u_re[k] = iu_re;

            /* Bias traces (x = 1) */
            float or0, oi0;
            or0 = st->ebg_re[k]; oi0 = st->ebg_im[k];
            st->ebg_re[k] = lam_re * or0 - lam_im * oi0 + ig_re;
            st->ebg_im[k] = lam_re * oi0 + lam_im * or0 + ig_im;

            or0 = st->ebi_re[k]; oi0 = st->ebi_im[k];
            st->ebi_re[k] = lam_re * or0 - lam_im * oi0 + ii_re;
            st->ebi_im[k] = lam_re * oi0 + lam_im * or0 + ii_im;

            or0 = st->ebw_re[k]; oi0 = st->ebw_im[k];
            st->ebw_re[k] = lam_re * or0 - lam_im * oi0 + iw_re;
            st->ebw_im[k] = lam_re * oi0 + lam_im * or0 + iw_im;

            or0 = st->ebu_re[k]; oi0 = st->ebu_im[k];
            st->ebu_re[k] = lam_re * or0 - lam_im * oi0 + iu_re;
            st->ebu_im[k] = lam_re * oi0 + lam_im * or0;

            /* Weight traces [H * Dg] — SSE2 vectorized */
            float *egr = st->eg_re + row, *egi = st->eg_im + row;
            float *eir = st->ei_re + row, *eii = st->ei_im + row;
            float *ewr = st->ew_re + row, *ewi = st->ew_im + row;
            float *eur = st->eu_re + row, *eui = st->eu_im + row;

            int j = 0;
#if HOPE_USE_SSE2
            __m128 vlr = _mm_set1_ps(lam_re), vli = _mm_set1_ps(lam_im);
            __m128 vigr = _mm_set1_ps(ig_re), vigi = _mm_set1_ps(ig_im);
            __m128 viir = _mm_set1_ps(ii_re), viii = _mm_set1_ps(ii_im);
            __m128 viwr = _mm_set1_ps(iw_re), viwi = _mm_set1_ps(iw_im);
            __m128 viur = _mm_set1_ps(iu_re);
            for (; j + 3 < Dg; j += 4) {
                __m128 vx = _mm_loadu_ps(xg + j);
                __m128 r, im, nr, ni;

                r = _mm_loadu_ps(egr + j); im = _mm_loadu_ps(egi + j);
                nr = _mm_add_ps(_mm_sub_ps(_mm_mul_ps(vlr, r), _mm_mul_ps(vli, im)), _mm_mul_ps(vigr, vx));
                ni = _mm_add_ps(_mm_add_ps(_mm_mul_ps(vlr, im), _mm_mul_ps(vli, r)), _mm_mul_ps(vigi, vx));
                _mm_storeu_ps(egr + j, nr); _mm_storeu_ps(egi + j, ni);

                r = _mm_loadu_ps(eir + j); im = _mm_loadu_ps(eii + j);
                nr = _mm_add_ps(_mm_sub_ps(_mm_mul_ps(vlr, r), _mm_mul_ps(vli, im)), _mm_mul_ps(viir, vx));
                ni = _mm_add_ps(_mm_add_ps(_mm_mul_ps(vlr, im), _mm_mul_ps(vli, r)), _mm_mul_ps(viii, vx));
                _mm_storeu_ps(eir + j, nr); _mm_storeu_ps(eii + j, ni);

                r = _mm_loadu_ps(ewr + j); im = _mm_loadu_ps(ewi + j);
                nr = _mm_add_ps(_mm_sub_ps(_mm_mul_ps(vlr, r), _mm_mul_ps(vli, im)), _mm_mul_ps(viwr, vx));
                ni = _mm_add_ps(_mm_add_ps(_mm_mul_ps(vlr, im), _mm_mul_ps(vli, r)), _mm_mul_ps(viwi, vx));
                _mm_storeu_ps(ewr + j, nr); _mm_storeu_ps(ewi + j, ni);

                r = _mm_loadu_ps(eur + j); im = _mm_loadu_ps(eui + j);
                nr = _mm_add_ps(_mm_sub_ps(_mm_mul_ps(vlr, r), _mm_mul_ps(vli, im)), _mm_mul_ps(viur, vx));
                ni = _mm_add_ps(_mm_mul_ps(vlr, im), _mm_mul_ps(vli, r));
                _mm_storeu_ps(eur + j, nr); _mm_storeu_ps(eui + j, ni);
            }
#endif
            for (; j < Dg; j++) {
                float xj = xg[j];
                float r, im;

                r = egr[j]; im = egi[j];
                egr[j] = lam_re * r - lam_im * im + ig_re * xj;
                egi[j] = lam_re * im + lam_im * r + ig_im * xj;

                r = eir[j]; im = eii[j];
                eir[j] = lam_re * r - lam_im * im + ii_re * xj;
                eii[j] = lam_re * im + lam_im * r + ii_im * xj;

                r = ewr[j]; im = ewi[j];
                ewr[j] = lam_re * r - lam_im * im + iw_re * xj;
                ewi[j] = lam_re * im + lam_im * r + iw_im * xj;

                r = eur[j]; im = eui[j];
                eur[j] = lam_re * r - lam_im * im + iu_re * xj;
                eui[j] = lam_re * im + lam_im * r;
            }
        }

        st->h_t[k]     = tanhf(z1_re);
        st->h_t[H + k] = tanhf(z1_im);
    }

    /* 2. Instantaneous SwiGLU + Linear Skip Readout (FP32, Q8_0, or Q4_0) */
    const float *h = st->h_t;
    const bool add_res = (layer->cfg.use_residual && Dout == D);

    if (layer->has_q4) {
        const int nb_h = (Dh  + Q4_BLK - 1) / Q4_BLK;
        const int nb_s = (Dff + Q4_BLK - 1) / Q4_BLK;
        Q8ActBlock hb_stack[128], sb_stack[128];
        Q8ActBlock *hb = (nb_h <= 128) ? hb_stack : (Q8ActBlock *)malloc((size_t)nb_h * sizeof(Q8ActBlock));
        Q8ActBlock *sb = (nb_s <= 128) ? sb_stack : (Q8ActBlock *)malloc((size_t)nb_s * sizeof(Q8ActBlock));
        q4_quantize_vec_blocks(h, Dh, hb);

        int use_omp = !track_traces;
        memcpy(st->a_t, layer->b_a, (size_t)Dff * sizeof(float));
        memcpy(st->b_t, layer->b_b, (size_t)Dff * sizeof(float));
        q4_matvec(&layer->q4W_a, hb, st->a_t, 1, use_omp);
        q4_matvec(&layer->q4W_b, hb, st->b_t, 1, use_omp);

        for (int m = 0; m < Dff; m++) {
            float a = st->a_t[m];
            st->s_t[m] = (a * hope_sigmoid_f(a)) * st->b_t[m];
        }

        q4_quantize_vec_blocks(st->s_t, Dff, sb);
        memcpy(st->y_t, layer->b_out, (size_t)Dout * sizeof(float));
        q4_matvec(&layer->q4W_out,  sb, st->y_t, 1, use_omp);
        q4_matvec(&layer->q4W_skip, hb, st->y_t, 1, use_omp);
        if (add_res) {
            for (int o = 0; o < Dout; o++) st->y_t[o] += x_in[o];
        }
        if (y_out) memcpy(y_out, st->y_t, (size_t)Dout * sizeof(float));

        if (nb_h > 128) free(hb);
        if (nb_s > 128) free(sb);
    } else if (layer->has_q8) {
        int16_t h16_stack[4096], s16_stack[4096];
        int16_t *h16 = (Dh  <= 4096) ? h16_stack : (int16_t *)malloc((size_t)Dh  * sizeof(int16_t));
        int16_t *s16 = (Dff <= 4096) ? s16_stack : (int16_t *)malloc((size_t)Dff * sizeof(int16_t));
        float h_sc = 0.0f, s_sc = 0.0f;
        q8_quantize_vec_i16(h, Dh, h16, &h_sc);

        int use_omp = !track_traces;
        memcpy(st->a_t, layer->b_a, (size_t)Dff * sizeof(float));
        memcpy(st->b_t, layer->b_b, (size_t)Dff * sizeof(float));
        q8_matvec_i16(&layer->qW_a, h16, h_sc, st->a_t, 1, use_omp);
        q8_matvec_i16(&layer->qW_b, h16, h_sc, st->b_t, 1, use_omp);

        for (int m = 0; m < Dff; m++) {
            float a = st->a_t[m];
            st->s_t[m] = (a * hope_sigmoid_f(a)) * st->b_t[m];
        }

        q8_quantize_vec_i16(st->s_t, Dff, s16, &s_sc);
        memcpy(st->y_t, layer->b_out, (size_t)Dout * sizeof(float));
        q8_matvec_i16(&layer->qW_out,  s16, s_sc, st->y_t, 1, use_omp);
        q8_matvec_i16(&layer->qW_skip, h16, h_sc, st->y_t, 1, use_omp);
        if (add_res) {
            for (int o = 0; o < Dout; o++) st->y_t[o] += x_in[o];
        }
        if (y_out) memcpy(y_out, st->y_t, (size_t)Dout * sizeof(float));

        if (Dh  > 4096) free(h16);
        if (Dff > 4096) free(s16);
    } else {
        for (int m = 0; m < Dff; m++) {
            const size_t row = (size_t)m * (size_t)Dh;
            float a = layer->b_a[m] + hope_dot_f(layer->W_a + row, h, Dh);
            float b = layer->b_b[m] + hope_dot_f(layer->W_b + row, h, Dh);
            st->a_t[m] = a;
            st->b_t[m] = b;
            st->s_t[m] = (a * hope_sigmoid_f(a)) * b;
        }

        const float *s = st->s_t;
#ifdef _OPENMP
        if (!track_traces && (size_t)Dout * (size_t)(Dff + Dh) >= 3000000U) {
            int o;
            #pragma omp parallel for schedule(static)
            for (o = 0; o < Dout; o++) {
                float y = layer->b_out[o]
                        + hope_dot_f(layer->W_out  + (size_t)o * (size_t)Dff, s, Dff)
                        + hope_dot_f(layer->W_skip + (size_t)o * (size_t)Dh,  h, Dh);
                if (add_res) y += x_in[o];
                st->y_t[o] = y;
                if (y_out) y_out[o] = y;
            }
        } else
#endif
        {
            for (int o = 0; o < Dout; o++) {
                float y = layer->b_out[o]
                        + hope_dot_f(layer->W_out  + (size_t)o * (size_t)Dff, s, Dff)
                        + hope_dot_f(layer->W_skip + (size_t)o * (size_t)Dh,  h, Dh);
                if (add_res) y += x_in[o];
                st->y_t[o] = y;
                if (y_out) y_out[o] = y;
            }
        }
    }
}

void rtrl_layer_backward_step(const RtrlLayer *layer, const RtrlState *st,
                              const float *dy_out, RtrlGrad *grad, float *dx_in) {
    const int D    = layer->cfg.d_in;
    const int ng   = rtrl_effective_groups(&layer->cfg);
    const int ck   = rtrl_effective_conv_k(&layer->cfg);
    const int Dg   = D / ng;
    const int H    = layer->cfg.h_dim;
    const int Hpg  = H / ng;
    const int Dh   = 2 * H;
    const int Dff  = layer->cfg.d_ff;
    const int Dout = layer->cfg.d_out;

    RtrlLayout L = rtrl_compute_layout(&layer->cfg);
    float *gb = grad->grad_buf;

    float *g_rms   = layer->cfg.use_rmsnorm ? (gb + L.off_rms) : NULL;
    float *g_Wconv = (ck > 0) ? (gb + L.off_Wconv) : NULL;
    float *g_bconv = (ck > 0) ? (gb + L.off_bconv) : NULL;
    float *g_Wg    = gb + L.off_Wg,   *g_bg   = gb + L.off_bg;
    float *g_Wi    = gb + L.off_Wi,   *g_bi   = gb + L.off_bi;
    float *g_Ww    = gb + L.off_Ww,   *g_bw   = gb + L.off_bw;
    float *g_Ure   = gb + L.off_Ure,  *g_bre  = gb + L.off_bre;
    float *g_Uim   = gb + L.off_Uim,  *g_bim  = gb + L.off_bim;
    float *g_Wa    = gb + L.off_Wa,   *g_ba   = gb + L.off_ba;
    float *g_Wb    = gb + L.off_Wb,   *g_bb   = gb + L.off_bb;
    float *g_Wout  = gb + L.off_Wout, *g_bout = gb + L.off_bout;
    float *g_Wskip = gb + L.off_Wskip;

    float ds_stack[1024];
    float dh_stack[1024];
    float dx_stack[1024];
    float *ds      = (Dff <= 1024) ? ds_stack : (float *)calloc((size_t)Dff, sizeof(float));
    float *dh      = (Dh  <= 1024) ? dh_stack : (float *)calloc((size_t)Dh,  sizeof(float));
    float *dx_norm = (D   <= 1024) ? dx_stack : (float *)calloc((size_t)D,   sizeof(float));
    if (Dff <= 1024) memset(ds, 0, (size_t)Dff * sizeof(float));
    if (Dh  <= 1024) memset(dh, 0, (size_t)Dh  * sizeof(float));
    if (D   <= 1024) memset(dx_norm, 0, (size_t)D * sizeof(float));

    const float *h = st->h_t;
    const float *s = st->s_t;

    /* 1. Readout backward (SSE2 axpy) */
    for (int o = 0; o < Dout; o++) {
        float dyo = dy_out[o];
        if (dyo == 0.0f) continue;
        g_bout[o] += dyo;

        const float *wo = layer->W_out  + (size_t)o * (size_t)Dff;
        float *gwo      = g_Wout        + (size_t)o * (size_t)Dff;
        hope_axpy_f(gwo, s,  dyo, Dff);
        hope_axpy_f(ds,  wo, dyo, Dff);

        const float *ws = layer->W_skip + (size_t)o * (size_t)Dh;
        float *gws      = g_Wskip       + (size_t)o * (size_t)Dh;
        hope_axpy_f(gws, h,  dyo, Dh);
        hope_axpy_f(dh,  ws, dyo, Dh);
    }

    for (int m = 0; m < Dff; m++) {
        float a     = st->a_t[m];
        float b     = st->b_t[m];
        float sig_a = hope_sigmoid_f(a);
        float dsilu = sig_a * (1.0f + a * (1.0f - sig_a));
        float dsm   = ds[m];
        float da    = dsm * b * dsilu;
        float db    = dsm * (a * sig_a);

        g_ba[m] += da;
        g_bb[m] += db;

        const size_t row = (size_t)m * (size_t)Dh;
        const float *wa = layer->W_a + row;
        const float *wb = layer->W_b + row;
        float *gwa = g_Wa + row;
        float *gwb = g_Wb + row;

        int p = 0;
#if HOPE_USE_SSE2
        __m128 vda = _mm_set1_ps(da), vdb = _mm_set1_ps(db);
        for (; p + 3 < Dh; p += 4) {
            __m128 vh = _mm_loadu_ps(h + p);
            _mm_storeu_ps(gwa + p, _mm_add_ps(_mm_loadu_ps(gwa + p), _mm_mul_ps(vda, vh)));
            _mm_storeu_ps(gwb + p, _mm_add_ps(_mm_loadu_ps(gwb + p), _mm_mul_ps(vdb, vh)));
            __m128 vdh = _mm_loadu_ps(dh + p);
            vdh = _mm_add_ps(vdh, _mm_mul_ps(vda, _mm_loadu_ps(wa + p)));
            vdh = _mm_add_ps(vdh, _mm_mul_ps(vdb, _mm_loadu_ps(wb + p)));
            _mm_storeu_ps(dh + p, vdh);
        }
#endif
        for (; p < Dh; p++) {
            float hp = h[p];
            gwa[p] += da * hp;
            gwb[p] += db * hp;
            dh[p]  += da * wa[p] + db * wb[p];
        }
    }

    /* 2. Contract dz with exact forward traces + compute instantaneous spatial Jacobian */
    const bool need_dx = (dx_in != NULL) || layer->cfg.use_rmsnorm || (ck > 0);

    for (int k = 0; k < H; k++) {
        float hre  = h[k];
        float him  = h[H + k];
        float dzr  = dh[k]     * (1.0f - hre * hre);
        float dzi  = dh[H + k] * (1.0f - him * him);

        /* Bias gradients via exact forward bias traces */
        g_bg[k]  += dzr * st->ebg_re[k] + dzi * st->ebg_im[k];
        g_bi[k]  += dzr * st->ebi_re[k] + dzi * st->ebi_im[k];
        g_bw[k]  += dzr * st->ebw_re[k] + dzi * st->ebw_im[k];
        g_bre[k] += dzr * st->ebu_re[k] + dzi * st->ebu_im[k];
        g_bim[k] += -dzr * st->ebu_im[k] + dzi * st->ebu_re[k];

        const int grp = (ng > 1) ? (k / Hpg) : 0;
        const size_t row = (size_t)k * (size_t)Dg;
        const float *egr = st->eg_re + row, *egi = st->eg_im + row;
        const float *eir = st->ei_re + row, *eii = st->ei_im + row;
        const float *ewr = st->ew_re + row, *ewi = st->ew_im + row;
        const float *eur = st->eu_re + row, *eui = st->eu_im + row;

        float *gwg = g_Wg  + row;
        float *gwi = g_Wi  + row;
        float *gww = g_Ww  + row;
        float *gur = g_Ure + row;
        float *gui = g_Uim + row;

        int j = 0;
#if HOPE_USE_SSE2
        __m128 vdzr = _mm_set1_ps(dzr), vdzi = _mm_set1_ps(dzi);
        for (; j + 3 < Dg; j += 4) {
            __m128 tr, ti;
            tr = _mm_loadu_ps(egr + j); ti = _mm_loadu_ps(egi + j);
            _mm_storeu_ps(gwg + j, _mm_add_ps(_mm_loadu_ps(gwg + j), _mm_add_ps(_mm_mul_ps(vdzr, tr), _mm_mul_ps(vdzi, ti))));

            tr = _mm_loadu_ps(eir + j); ti = _mm_loadu_ps(eii + j);
            _mm_storeu_ps(gwi + j, _mm_add_ps(_mm_loadu_ps(gwi + j), _mm_add_ps(_mm_mul_ps(vdzr, tr), _mm_mul_ps(vdzi, ti))));

            tr = _mm_loadu_ps(ewr + j); ti = _mm_loadu_ps(ewi + j);
            _mm_storeu_ps(gww + j, _mm_add_ps(_mm_loadu_ps(gww + j), _mm_add_ps(_mm_mul_ps(vdzr, tr), _mm_mul_ps(vdzi, ti))));

            tr = _mm_loadu_ps(eur + j); ti = _mm_loadu_ps(eui + j);
            _mm_storeu_ps(gur + j, _mm_add_ps(_mm_loadu_ps(gur + j), _mm_add_ps(_mm_mul_ps(vdzr, tr), _mm_mul_ps(vdzi, ti))));
            _mm_storeu_ps(gui + j, _mm_add_ps(_mm_loadu_ps(gui + j), _mm_sub_ps(_mm_mul_ps(vdzi, tr), _mm_mul_ps(vdzr, ti))));
        }
#endif
        for (; j < Dg; j++) {
            gwg[j] += dzr * egr[j] + dzi * egi[j];
            gwi[j] += dzr * eir[j] + dzi * eii[j];
            gww[j] += dzr * ewr[j] + dzi * ewi[j];
            gur[j] += dzr * eur[j] + dzi * eui[j];
            gui[j] += -dzr * eui[j] + dzi * eur[j];
        }

        if (need_dx) {
            float dag  = dzr * st->imm_g_re[k] + dzi * st->imm_g_im[k];
            float dai  = dzr * st->imm_i_re[k] + dzi * st->imm_i_im[k];
            float dw   = dzr * st->imm_w_re[k] + dzi * st->imm_w_im[k];
            float dure = dzr * st->imm_u_re[k];
            float duim = dzi * st->imm_u_re[k];

            const float *wg = layer->W_g  + row;
            const float *wi = layer->W_i  + row;
            const float *ww = layer->W_w  + row;
            const float *ur = layer->U_re + row;
            const float *ui = layer->U_im + row;
            float *dxg = dx_norm + grp * Dg;

            int jj = 0;
#if HOPE_USE_SSE2
            __m128 vdag = _mm_set1_ps(dag), vdai = _mm_set1_ps(dai), vdw = _mm_set1_ps(dw);
            __m128 vdur = _mm_set1_ps(dure), vdui = _mm_set1_ps(duim);
            for (; jj + 3 < Dg; jj += 4) {
                __m128 acc = _mm_loadu_ps(dxg + jj);
                acc = _mm_add_ps(acc, _mm_mul_ps(vdag, _mm_loadu_ps(wg + jj)));
                acc = _mm_add_ps(acc, _mm_mul_ps(vdai, _mm_loadu_ps(wi + jj)));
                acc = _mm_add_ps(acc, _mm_mul_ps(vdw,  _mm_loadu_ps(ww + jj)));
                acc = _mm_add_ps(acc, _mm_mul_ps(vdur, _mm_loadu_ps(ur + jj)));
                acc = _mm_add_ps(acc, _mm_mul_ps(vdui, _mm_loadu_ps(ui + jj)));
                _mm_storeu_ps(dxg + jj, acc);
            }
#endif
            for (; jj < Dg; jj++) {
                dxg[jj] += dag * wg[jj] + dai * wi[jj] + dw * ww[jj]
                         + dure * ur[jj] + duim * ui[jj];
            }
        }
    }

    /* 3. Backprop spatial gradient through optional Conv1D, RMSNorm + residual skip */
    if (ck > 0) {
        for (int j = 0; j < D; j++) {
            float dxr = dx_norm[j];
            g_bconv[j] += dxr;
            float *gwc = g_Wconv + (size_t)j * (size_t)ck;
            for (int c = 0; c < ck; c++) {
                gwc[c] += dxr * st->conv_hist[(size_t)c * (size_t)D + (size_t)j];
            }
            /* Instantaneous step-t spatial Jacobian through c=0 tap */
            dx_norm[j] = dxr * layer->W_conv[(size_t)j * (size_t)ck];
        }
    }

    if (layer->cfg.use_rmsnorm) {
        float dx_raw_stack[1024];
        float *dx_raw = (D <= 1024) ? dx_raw_stack : (float *)malloc((size_t)D * sizeof(float));
        hope_rmsnorm_bwd_f(st->x_raw, layer->rms_scale, st->inv_rms,
                           dx_norm, dx_raw, g_rms, D);
        if (dx_in) {
            const bool add_res = (layer->cfg.use_residual && Dout == D);
            for (int j = 0; j < D; j++) {
                dx_in[j] = dx_raw[j] + (add_res ? dy_out[j] : 0.0f);
            }
        }
        if (D > 1024) free(dx_raw);
    } else if (dx_in) {
        const bool add_res = (layer->cfg.use_residual && Dout == D);
        for (int j = 0; j < D; j++) {
            dx_in[j] = dx_norm[j] + (add_res ? dy_out[j] : 0.0f);
        }
    }

    if (Dff > 1024) free(ds);
    if (Dh  > 1024) free(dh);
    if (D   > 1024) free(dx_norm);
}

static void adamw_slice(float *p, const float *g, float *m, float *v,
                        size_t n, float scale, float lr, float b1, float b2,
                        float step_size, float inv_sqrt_bc2, float eps, float wd) {
    for (size_t i = 0; i < n; i++) {
        float gi = g[i] * scale;
        m[i] = b1 * m[i] + (1.0f - b1) * gi;
        v[i] = b2 * v[i] + (1.0f - b2) * gi * gi;
        float denom = sqrtf(v[i]) * inv_sqrt_bc2 + eps;
        p[i] -= lr * wd * p[i] + step_size * (m[i] / denom);
    }
}

void rtrl_layer_adamw_step(RtrlLayer *layer, const RtrlGrad *grad,
                           float *m, float *v, const HopeAdamWConfig *cfg) {
    size_t n = layer->num_params;
    float scale = 1.0f;
    if (cfg->grad_clip > 0.0f) {
        double norm2 = 0.0;
        for (size_t i = 0; i < n; i++) {
            norm2 += (double)grad->grad_buf[i] * (double)grad->grad_buf[i];
        }
        double norm = sqrt(norm2);
        if (norm > (double)cfg->grad_clip) {
            scale = (float)((double)cfg->grad_clip / norm);
        }
    }

    float b1 = cfg->beta1, b2 = cfg->beta2;
    float bc1 = 1.0f - powf(b1, (float)cfg->step);
    float bc2 = 1.0f - powf(b2, (float)cfg->step);
    float step_size = cfg->lr / (bc1 > 1e-12f ? bc1 : 1e-12f);
    float inv_sqrt_bc2 = 1.0f / sqrtf(bc2 > 1e-12f ? bc2 : 1e-12f);
    float lr = cfg->lr, eps = cfg->eps, wd = cfg->weight_decay;

    RtrlLayout L = rtrl_compute_layout(&layer->cfg);
    int ng = rtrl_effective_groups(&layer->cfg);
    int ck = rtrl_effective_conv_k(&layer->cfg);
    size_t D = (size_t)layer->cfg.d_in, Dg = (size_t)(layer->cfg.d_in / ng);
    size_t H = (size_t)layer->cfg.h_dim;
    size_t Dh = 2U * H, Dff = (size_t)layer->cfg.d_ff, Dout = (size_t)layer->cfg.d_out;
    float *P = layer->param_buf;
    const float *G = grad->grad_buf;

    if (layer->cfg.use_rmsnorm) {
        adamw_slice(P + L.off_rms, G + L.off_rms, m + L.off_rms, v + L.off_rms,
                    D, scale, lr, b1, b2, step_size, inv_sqrt_bc2, eps, 0.0f);
    }
    if (ck > 0) {
        adamw_slice(P + L.off_Wconv, G + L.off_Wconv, m + L.off_Wconv, v + L.off_Wconv,
                    D * (size_t)ck, scale, lr, b1, b2, step_size, inv_sqrt_bc2, eps, wd);
        adamw_slice(P + L.off_bconv, G + L.off_bconv, m + L.off_bconv, v + L.off_bconv,
                    D, scale, lr, b1, b2, step_size, inv_sqrt_bc2, eps, 0.0f);
    }
    adamw_slice(P + L.off_Wg,    G + L.off_Wg,    m + L.off_Wg,    v + L.off_Wg,    H * Dg,     scale, lr, b1, b2, step_size, inv_sqrt_bc2, eps, wd);
    adamw_slice(P + L.off_bg,    G + L.off_bg,    m + L.off_bg,    v + L.off_bg,    H,          scale, lr, b1, b2, step_size, inv_sqrt_bc2, eps, 0.0f);
    adamw_slice(P + L.off_Wi,    G + L.off_Wi,    m + L.off_Wi,    v + L.off_Wi,    H * Dg,     scale, lr, b1, b2, step_size, inv_sqrt_bc2, eps, wd);
    adamw_slice(P + L.off_bi,    G + L.off_bi,    m + L.off_bi,    v + L.off_bi,    H,          scale, lr, b1, b2, step_size, inv_sqrt_bc2, eps, 0.0f);
    adamw_slice(P + L.off_Ww,    G + L.off_Ww,    m + L.off_Ww,    v + L.off_Ww,    H * Dg,     scale, lr, b1, b2, step_size, inv_sqrt_bc2, eps, wd);
    adamw_slice(P + L.off_bw,    G + L.off_bw,    m + L.off_bw,    v + L.off_bw,    H,          scale, lr, b1, b2, step_size, inv_sqrt_bc2, eps, 0.0f);
    adamw_slice(P + L.off_Ure,   G + L.off_Ure,   m + L.off_Ure,   v + L.off_Ure,   H * Dg,     scale, lr, b1, b2, step_size, inv_sqrt_bc2, eps, wd);
    adamw_slice(P + L.off_bre,   G + L.off_bre,   m + L.off_bre,   v + L.off_bre,   H,          scale, lr, b1, b2, step_size, inv_sqrt_bc2, eps, 0.0f);
    adamw_slice(P + L.off_Uim,   G + L.off_Uim,   m + L.off_Uim,   v + L.off_Uim,   H * Dg,     scale, lr, b1, b2, step_size, inv_sqrt_bc2, eps, wd);
    adamw_slice(P + L.off_bim,   G + L.off_bim,   m + L.off_bim,   v + L.off_bim,   H,          scale, lr, b1, b2, step_size, inv_sqrt_bc2, eps, 0.0f);
    adamw_slice(P + L.off_Wa,    G + L.off_Wa,    m + L.off_Wa,    v + L.off_Wa,    Dff * Dh,   scale, lr, b1, b2, step_size, inv_sqrt_bc2, eps, wd);
    adamw_slice(P + L.off_ba,    G + L.off_ba,    m + L.off_ba,    v + L.off_ba,    Dff,        scale, lr, b1, b2, step_size, inv_sqrt_bc2, eps, 0.0f);
    adamw_slice(P + L.off_Wb,    G + L.off_Wb,    m + L.off_Wb,    v + L.off_Wb,    Dff * Dh,   scale, lr, b1, b2, step_size, inv_sqrt_bc2, eps, wd);
    adamw_slice(P + L.off_bb,    G + L.off_bb,    m + L.off_bb,    v + L.off_bb,    Dff,        scale, lr, b1, b2, step_size, inv_sqrt_bc2, eps, 0.0f);
    adamw_slice(P + L.off_Wout,  G + L.off_Wout,  m + L.off_Wout,  v + L.off_Wout,  Dout * Dff, scale, lr, b1, b2, step_size, inv_sqrt_bc2, eps, wd);
    adamw_slice(P + L.off_bout,  G + L.off_bout,  m + L.off_bout,  v + L.off_bout,  Dout,       scale, lr, b1, b2, step_size, inv_sqrt_bc2, eps, 0.0f);
    adamw_slice(P + L.off_Wskip, G + L.off_Wskip, m + L.off_Wskip, v + L.off_Wskip, Dout * Dh,  scale, lr, b1, b2, step_size, inv_sqrt_bc2, eps, wd);
}
