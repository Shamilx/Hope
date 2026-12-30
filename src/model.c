#include "hope/model.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#  define HOPE_MODEL_SSE2 1
#  include <emmintrin.h>
#else
#  define HOPE_MODEL_SSE2 0
#endif

static inline float model_dot_f(const float *a, const float *b, int n) {
#if HOPE_MODEL_SSE2
    __m128 acc0 = _mm_setzero_ps();
    __m128 acc1 = _mm_setzero_ps();
    int c = 0;
    for (; c + 7 < n; c += 8) {
        acc0 = _mm_add_ps(acc0, _mm_mul_ps(_mm_loadu_ps(a + c),     _mm_loadu_ps(b + c)));
        acc1 = _mm_add_ps(acc1, _mm_mul_ps(_mm_loadu_ps(a + c + 4), _mm_loadu_ps(b + c + 4)));
    }
    acc0 = _mm_add_ps(acc0, acc1);
    for (; c + 3 < n; c += 4) {
        acc0 = _mm_add_ps(acc0, _mm_mul_ps(_mm_loadu_ps(a + c), _mm_loadu_ps(b + c)));
    }
    __m128 shuf = _mm_shuffle_ps(acc0, acc0, _MM_SHUFFLE(2, 3, 0, 1));
    acc0 = _mm_add_ps(acc0, shuf);
    shuf = _mm_movehl_ps(shuf, acc0);
    acc0 = _mm_add_ss(acc0, shuf);
    float acc = _mm_cvtss_f32(acc0);
    for (; c < n; c++) acc += a[c] * b[c];
    return acc;
#else
    float acc = 0.0f;
    for (int c = 0; c < n; c++) acc += a[c] * b[c];
    return acc;
#endif
}

static void build_orthonormal_proj(float *P, int rows, int cols, uint64_t seed) {
    HopeRng rng;
    hope_rng_seed(&rng, seed);

    for (int r = 0; r < rows; r++) {
        float *row = P + (size_t)r * (size_t)cols;
        for (int c = 0; c < cols; c++) row[c] = hope_rng_normal_f(&rng);
        for (int prev = 0; prev < r; prev++) {
            const float *prow = P + (size_t)prev * (size_t)cols;
            double dot = 0.0;
            for (int c = 0; c < cols; c++) dot += (double)row[c] * (double)prow[c];
            float df = (float)dot;
            for (int c = 0; c < cols; c++) row[c] -= df * prow[c];
        }
        hope_l2_normalize_f(row, cols, 1e-12f);
    }
}

static int hope_model_init_internal(HopeModel *m, const HopeConfig *cfg, bool for_q8_load) {
    memset(m, 0, sizeof(*m));
    m->cfg = *cfg;
    if (m->cfg.n_layers <= 0) m->cfg.n_layers = 2;
    if (m->cfg.n_layers > HOPE_MAX_LAYERS) m->cfg.n_layers = HOPE_MAX_LAYERS;
    if (m->cfg.n_groups <= 0) m->cfg.n_groups = 1;
    if (m->cfg.conv_k < 0) m->cfg.conv_k = 0;
    if (m->cfg.conv_k > HOPE_MAX_CONV_K) m->cfg.conv_k = HOPE_MAX_CONV_K;
    m->n_layers = m->cfg.n_layers;
    bpe_init(&m->bpe);

    const int V   = m->cfg.vocab_size;
    const int D   = m->cfg.d_model;
    const int H   = m->cfg.h_dim;
    const int Dff = m->cfg.d_ff;
    const int L   = m->n_layers;

    HopeRng rng;
    hope_rng_seed(&rng, m->cfg.seed);

    if (!for_q8_load) {
        m->E = (float *)malloc((size_t)V * (size_t)D * sizeof(float));
        if (!m->E) { hope_model_free(m); return -1; }
        float s_e = 1.0f / sqrtf((float)D);
        for (size_t i = 0; i < (size_t)V * (size_t)D; i++) {
            m->E[i] = hope_rng_normal_f(&rng) * s_e;
        }
    }

    if (m->cfg.is_delta) {
        m->cfg.tie_embeddings = true;
        if (m->cfg.n_heads <= 0) m->cfg.n_heads = 1;
        if (m->cfg.n_kv_heads <= 0) m->cfg.n_kv_heads = m->cfg.n_heads;
        if (m->cfg.head_dim <= 0) m->cfg.head_dim = D / m->cfg.n_heads;
        if (m->cfg.rms_eps <= 0.0f) m->cfg.rms_eps = 1e-5f;
        if (m->cfg.conv_k <= 0) m->cfg.conv_k = DELTA_CONV_K;
        if (m->cfg.rope_theta <= 0.0f) m->cfg.rope_theta = 1000000.0f;
    }

    if (m->cfg.tie_embeddings) {
        m->final_rms = (float *)malloc((size_t)D * sizeof(float));
        if (!m->final_rms) { hope_model_free(m); return -1; }
        for (int d = 0; d < D; d++) m->final_rms[d] = 1.0f;
    }

    for (int l = 0; l < L; l++) {
        if (m->cfg.is_delta) {
            bool l_is_swa = (m->cfg.swa_every > 0) && (((l + 1) % m->cfg.swa_every) == 0);
            if (delta_layer_init_ex(&m->dlayers[l], D, Dff,
                                    m->cfg.n_heads, m->cfg.n_kv_heads,
                                    m->cfg.conv_k, m->cfg.rms_eps,
                                    l_is_swa, m->cfg.swa_window, m->cfg.rope_theta,
                                    for_q8_load, for_q8_load ? NULL : &rng) != 0) {
                hope_model_free(m);
                return -1;
            }
        } else {
            RtrlLayerConfig lc;
            memset(&lc, 0, sizeof(lc));
            lc.d_in         = D;
            lc.h_dim        = H;
            lc.d_ff         = Dff;
            lc.d_out        = (m->cfg.tie_embeddings || l < L - 1) ? D : V;
            lc.n_groups     = m->cfg.n_groups;
            lc.conv_k       = m->cfg.conv_k;
            lc.g_min        = 0.50f;
            lc.g_max        = 0.995f;
            lc.b_i_init     = -1.0f;
            lc.use_rmsnorm  = true;
            lc.use_residual = (m->cfg.tie_embeddings || l < L - 1);
            if (for_q8_load) {
                memset(&m->layers[l], 0, sizeof(m->layers[l]));
                m->layers[l].cfg = lc;
            } else {
                if (rtrl_layer_init(&m->layers[l], &lc, &rng) != 0) {
                    hope_model_free(m);
                    return -1;
                }
            }
        }
    }

    /* PKM query input */
    m->proj_in_dim = m->cfg.is_delta ? (4 * D) : (H + 2 * H + 2 * D);
    m->P_proj = (float *)malloc((size_t)PKM_Q_DIM * (size_t)m->proj_in_dim * sizeof(float));
    if (!m->P_proj) { hope_model_free(m); return -1; }
    if (!for_q8_load) {
        build_orthonormal_proj(m->P_proj, PKM_Q_DIM, m->proj_in_dim, m->cfg.seed ^ 0x51A7F3C9ULL);
        HopeRng prng;
        hope_rng_seed(&prng, m->cfg.seed ^ 0xA5A5F00DULL);
        for (int r = 0; r < PKM_Q_DIM; r++) {
            m->P_phase[r] = hope_rng_uniform_f(&prng) * 6.2831853f;
        }
    }

    PkmConfig pcfg = { V, m->cfg.pkm_tau, m->cfg.pkm_clip };
    if (pkm_init(&m->pkm, &pcfg, m->cfg.seed ^ 0x9E3779B9ULL) != 0) {
        hope_model_free(m);
        return -1;
    }

    int mid_l = (L > 1) ? (L / 2) : 0;
    if (!m->cfg.tie_embeddings && mid_l >= L - 1 && L > 1) mid_l = L - 2;
    if (hippo_init(&m->hippo, D, mid_l) != 0) {
        hope_model_free(m);
        return -1;
    }

    return 0;
}

int hope_model_init(HopeModel *m, const HopeConfig *cfg) {
    return hope_model_init_internal(m, cfg, false);
}

size_t hope_model_core_params(const HopeModel *m) {
    size_t total = (size_t)m->cfg.vocab_size * (size_t)m->cfg.d_model;
    if (m->cfg.tie_embeddings) total += (size_t)m->cfg.d_model;
    for (int l = 0; l < m->n_layers; l++) {
        if (m->cfg.is_delta) {
            total += delta_layer_num_params(&m->dlayers[l]);
        } else if (m->layers[l].has_q4) {
            total += m->layers[l].num_params
                   + (size_t)m->layers[l].q4W_a.rows    * (size_t)m->layers[l].q4W_a.cols
                   + (size_t)m->layers[l].q4W_b.rows    * (size_t)m->layers[l].q4W_b.cols
                   + (size_t)m->layers[l].q4W_out.rows  * (size_t)m->layers[l].q4W_out.cols
                   + (size_t)m->layers[l].q4W_skip.rows * (size_t)m->layers[l].q4W_skip.cols;
        } else if (m->layers[l].has_q8) {
            total += m->layers[l].num_params
                   + (size_t)m->layers[l].qW_a.rows    * (size_t)m->layers[l].qW_a.cols
                   + (size_t)m->layers[l].qW_b.rows    * (size_t)m->layers[l].qW_b.cols
                   + (size_t)m->layers[l].qW_out.rows  * (size_t)m->layers[l].qW_out.cols
                   + (size_t)m->layers[l].qW_skip.rows * (size_t)m->layers[l].qW_skip.cols;
        } else {
            total += m->layers[l].num_params;
        }
    }
    return total;
}

int hope_model_quantize_q8(HopeModel *m) {
    if (m->has_q8) return 0;
    if (m->has_q4) return -1;
    if (q8_matrix_quantize(&m->qE, m->E, m->cfg.vocab_size, m->cfg.d_model) != 0) {
        return -1;
    }
    for (int l = 0; l < m->n_layers; l++) {
        int rc = m->cfg.is_delta
               ? delta_layer_quantize_q8(&m->dlayers[l])
               : rtrl_layer_quantize_q8(&m->layers[l]);
        if (rc != 0) return -1;
    }
    free(m->E);
    m->E = NULL;
    m->has_q8 = true;
    return 0;
}

int hope_model_quantize_q4(HopeModel *m) {
    if (m->has_q4) return 0;
    if (m->has_q8) {
        if (q4_matrix_from_q8(&m->q4E, &m->qE) != 0) return -1;
    } else {
        if (q4_matrix_quantize(&m->q4E, m->E, m->cfg.vocab_size, m->cfg.d_model) != 0) {
            return -1;
        }
    }
    for (int l = 0; l < m->n_layers; l++) {
        int rc = m->cfg.is_delta
               ? delta_layer_quantize_q4(&m->dlayers[l])
               : rtrl_layer_quantize_q4(&m->layers[l]);
        if (rc != 0) {
            q4_matrix_free(&m->q4E);
            return -1;
        }
    }
    if (m->has_q8) {
        q8_matrix_free(&m->qE);
        m->has_q8 = false;
    } else {
        free(m->E);
        m->E = NULL;
    }
    m->has_q4 = true;
    return 0;
}

void hope_model_free(HopeModel *m) {
    bpe_free(&m->bpe);
    free(m->E);
    if (m->has_q8) q8_matrix_free(&m->qE);
    if (m->has_q4) q4_matrix_free(&m->q4E);
    free(m->final_rms);
    free(m->P_proj);
    for (int l = 0; l < m->n_layers; l++) {
        if (m->cfg.is_delta) delta_layer_free(&m->dlayers[l]);
        else                 rtrl_layer_free(&m->layers[l]);
    }
    pkm_free(&m->pkm);
    hippo_free(&m->hippo);
    memset(m, 0, sizeof(*m));
}

int hope_state_init(HopeState *st, const HopeModel *m) {
    memset(st, 0, sizeof(*st));
    st->n_layers = m->n_layers;
    st->is_delta = m->cfg.is_delta;
    for (int l = 0; l < m->n_layers; l++) {
        int rc = m->cfg.is_delta
               ? delta_state_init(&st->dlayers[l], &m->dlayers[l])
               : rtrl_state_init(&st->layers[l], &m->layers[l].cfg);
        if (rc != 0) {
            hope_state_free(st);
            return -1;
        }
        if (m->cfg.tie_embeddings || l < m->n_layers - 1) {
            st->h_buf[l] = (float *)calloc((size_t)m->cfg.d_model, sizeof(float));
            if (!st->h_buf[l]) { hope_state_free(st); return -1; }
        }
    }

    st->h_final    = (float *)calloc((size_t)m->cfg.d_model, sizeof(float));
    st->e_cur_buf  = (float *)calloc((size_t)m->cfg.d_model, sizeof(float));
    st->e_prev_buf = (float *)calloc((size_t)m->cfg.d_model, sizeof(float));
    st->q_in       = (float *)calloc((size_t)m->proj_in_dim, sizeof(float));
    st->y_core     = (float *)calloc((size_t)m->cfg.vocab_size, sizeof(float));
    st->y_pkm      = (float *)calloc((size_t)m->cfg.vocab_size, sizeof(float));
    st->y_total    = (float *)calloc((size_t)m->cfg.vocab_size, sizeof(float));
    st->probs      = (float *)calloc((size_t)m->cfg.vocab_size, sizeof(float));
    st->tmp_v1     = (float *)calloc((size_t)m->cfg.vocab_size, sizeof(float));
    st->tmp_v2     = (float *)calloc((size_t)m->cfg.vocab_size, sizeof(float));

    if (!st->h_final || !st->e_cur_buf || !st->e_prev_buf || !st->q_in ||
        !st->y_core || !st->y_pkm || !st->y_total || !st->probs ||
        !st->tmp_v1 || !st->tmp_v2) {
        hope_state_free(st);
        return -1;
    }
    return 0;
}

void hope_state_reset(HopeState *st) {
    for (int l = 0; l < st->n_layers; l++) {
        if (st->is_delta) delta_state_reset(&st->dlayers[l]);
        else              rtrl_state_reset(&st->layers[l]);
    }
    st->prev_tok = 0;
    st->has_prev = false;
}

void hope_state_free(HopeState *st) {
    for (int l = 0; l < st->n_layers; l++) {
        if (st->is_delta) delta_state_free(&st->dlayers[l]);
        else              rtrl_state_free(&st->layers[l]);
        free(st->h_buf[l]);
    }
    free(st->h_final);
    free(st->e_cur_buf);
    free(st->e_prev_buf);
    free(st->q_in);
    free(st->y_core);
    free(st->y_pkm);
    free(st->y_total);
    free(st->probs);
    free(st->tmp_v1);
    free(st->tmp_v2);
    memset(st, 0, sizeof(*st));
}

int hope_grad_init(HopeGrad *g, const HopeModel *m) {
    memset(g, 0, sizeof(*g));
    g->nE = (size_t)m->cfg.vocab_size * (size_t)m->cfg.d_model;
    g->d_model = m->cfg.d_model;
    g->gE = (float *)calloc(g->nE, sizeof(float));
    if (!g->gE) return -1;
    if (m->cfg.tie_embeddings) {
        g->g_final_rms = (float *)calloc((size_t)m->cfg.d_model, sizeof(float));
        if (!g->g_final_rms) { hope_grad_free(g); return -1; }
    }
    g->n_layers = m->n_layers;
    for (int l = 0; l < m->n_layers; l++) {
        if (rtrl_grad_init(&g->layers[l], &m->layers[l]) != 0) {
            hope_grad_free(g);
            return -1;
        }
    }
    return 0;
}

void hope_grad_zero(HopeGrad *g) {
    if (g->gE) memset(g->gE, 0, g->nE * sizeof(float));
    if (g->g_final_rms && g->d_model > 0) {
        memset(g->g_final_rms, 0, (size_t)g->d_model * sizeof(float));
    }
    for (int l = 0; l < g->n_layers; l++) {
        rtrl_grad_zero(&g->layers[l]);
    }
}

void hope_grad_accum(HopeGrad *dst, const HopeGrad *src) {
    for (size_t i = 0; i < dst->nE; i++) dst->gE[i] += src->gE[i];
    if (dst->g_final_rms && src->g_final_rms) {
        for (int d = 0; d < dst->d_model; d++) dst->g_final_rms[d] += src->g_final_rms[d];
    }
    for (int l = 0; l < dst->n_layers; l++) {
        rtrl_grad_accum(&dst->layers[l], &src->layers[l]);
    }
}

bool hope_grad_has_nan(const HopeGrad *g) {
    if (hope_has_nan_f(g->gE, g->nE)) return true;
    if (g->g_final_rms && hope_has_nan_f(g->g_final_rms, (size_t)g->d_model)) return true;
    for (int l = 0; l < g->n_layers; l++) {
        if (hope_has_nan_f(g->layers[l].grad_buf, g->layers[l].num_params)) return true;
    }
    return false;
}

void hope_grad_free(HopeGrad *g) {
    free(g->gE);
    free(g->g_final_rms);
    for (int l = 0; l < g->n_layers; l++) {
        rtrl_grad_free(&g->layers[l]);
    }
    memset(g, 0, sizeof(*g));
}

int hope_opt_init(HopeOpt *opt, const HopeModel *m) {
    memset(opt, 0, sizeof(*opt));
    size_t nE = (size_t)m->cfg.vocab_size * (size_t)m->cfg.d_model;
    opt->mE = (float *)calloc(nE, sizeof(float));
    opt->vE = (float *)calloc(nE, sizeof(float));
    if (!opt->mE || !opt->vE) { hope_opt_free(opt); return -1; }
    if (m->cfg.tie_embeddings) {
        opt->m_final_rms = (float *)calloc((size_t)m->cfg.d_model, sizeof(float));
        opt->v_final_rms = (float *)calloc((size_t)m->cfg.d_model, sizeof(float));
        if (!opt->m_final_rms || !opt->v_final_rms) { hope_opt_free(opt); return -1; }
    }
    opt->n_layers = m->n_layers;
    for (int l = 0; l < m->n_layers; l++) {
        size_t np = m->layers[l].num_params;
        opt->mL[l] = (float *)calloc(np, sizeof(float));
        opt->vL[l] = (float *)calloc(np, sizeof(float));
        if (!opt->mL[l] || !opt->vL[l]) { hope_opt_free(opt); return -1; }
    }
    return 0;
}

void hope_opt_free(HopeOpt *opt) {
    free(opt->mE); free(opt->vE);
    free(opt->m_final_rms); free(opt->v_final_rms);
    for (int l = 0; l < opt->n_layers; l++) {
        free(opt->mL[l]);
        free(opt->vL[l]);
    }
    memset(opt, 0, sizeof(*opt));
}

static void copy_normalized_scaled(float *dst, const float *src, int n, float scale) {
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += src[i] * src[i];
    float inv = scale / sqrtf(ss + 1e-8f);
    for (int i = 0; i < n; i++) dst[i] = src[i] * inv;
}

static void hope_forward_step_ex(const HopeModel *m, HopeState *st,
                                 uint32_t tok, bool track_traces, bool need_pkm_lookup) {
    const int V  = m->cfg.vocab_size;
    const int D  = m->cfg.d_model;
    const int H  = m->cfg.h_dim;
    const int H2 = H / 2;
    const int Dh = 2 * H;
    const int L  = m->n_layers;
    if (tok >= (uint32_t)V) tok = 0;

    const float *e_cur;
    if (m->has_q4) {
        q4_dequant_row(&m->q4E, (int)tok, st->e_cur_buf);
        e_cur = st->e_cur_buf;
    } else if (m->has_q8) {
        q8_dequant_row(&m->qE, (int)tok, st->e_cur_buf);
        e_cur = st->e_cur_buf;
    } else {
        e_cur = m->E + (size_t)tok * (size_t)D;
    }

    /* 1. Pillar 1: Stacked L-Layer Core (0% Attention Delta-Rule v3 or RTRL v2) */
    const float *x_in = e_cur;
    if (m->cfg.is_delta) {
        for (int l = 0; l < L; l++) {
            delta_layer_forward(&m->dlayers[l], &st->dlayers[l], x_in, st->h_buf[l]);
            x_in = st->h_buf[l];
        }
    } else {
        for (int l = 0; l < L; l++) {
            float *y_dst = (!m->cfg.tie_embeddings && l == L - 1) ? st->y_core : st->h_buf[l];
            rtrl_layer_forward(&m->layers[l], &st->layers[l], x_in, y_dst, track_traces);
            x_in = y_dst;
        }
    }

    /* Weight-Tied Output Projection: RMSNorm(x_L) @ E^T */
    if (m->cfg.tie_embeddings) {
        float eps = (m->cfg.rms_eps > 0.0f) ? m->cfg.rms_eps : 1e-6f;
        hope_rmsnorm_fwd_f(x_in, m->final_rms, st->h_final, &st->inv_rms_final, D, eps);
        if (m->has_q4) {
            const int nb_d = (D + Q4_BLK - 1) / Q4_BLK;
            Q8ActBlock hb_stack[128];
            Q8ActBlock *hb = (nb_d <= 128) ? hb_stack : (Q8ActBlock *)malloc((size_t)nb_d * sizeof(Q8ActBlock));
            q4_quantize_vec_blocks(st->h_final, D, hb);
            q4_matvec(&m->q4E, hb, st->y_core, 0, !track_traces);
            if (nb_d > 128) free(hb);
        } else if (m->has_q8) {
            int16_t h16_stack[2048];
            int16_t *h16 = (D <= 2048) ? h16_stack : (int16_t *)malloc((size_t)D * sizeof(int16_t));
            float h_sc = 0.0f;
            q8_quantize_vec_i16(st->h_final, D, h16, &h_sc);
            q8_matvec_i16(&m->qE, h16, h_sc, st->y_core, 0, !track_traces);
            if (D > 2048) free(h16);
        } else {
#ifdef _OPENMP
            if (!track_traces && (size_t)V * (size_t)D >= 2000000U) {
                int v;
                #pragma omp parallel for schedule(static)
                for (v = 0; v < V; v++) {
                    st->y_core[v] = model_dot_f(m->E + (size_t)v * (size_t)D, st->h_final, D);
                }
            } else
#endif
            {
                for (int v = 0; v < V; v++) {
                    st->y_core[v] = model_dot_f(m->E + (size_t)v * (size_t)D, st->h_final, D);
                }
            }
        }
    }

    /* Soft-cap logits only when enabled (legacy RTRL = 7.0f; Delta-Rule KL distillation = 0.0f unbounded) */
    const float core_cap = m->cfg.is_delta ? m->cfg.softcap : 7.0f;
    if (core_cap > 0.0f) {
        const float inv_cap = 1.0f / core_cap;
        for (int v = 0; v < V; v++) {
            st->y_core[v] = core_cap * tanhf(st->y_core[v] * inv_cap);
        }
    }

    /*
     * 2. Pillar 2 (Pathway A): Always-On 65K RFF-NLMS Sparse-Row PKM
     *    Fast-skip RFF projection when PKM is empty and no PKM lookup/update is needed.
     */
    if (m->pkm.n_rows > 0 || need_pkm_lookup) {
        if (m->cfg.is_delta) {
            copy_normalized_scaled(st->q_in,         st->h_buf[0],     D, 1.0f);
            copy_normalized_scaled(st->q_in + D,     st->h_buf[L - 1], D, 0.25f);
            copy_normalized_scaled(st->q_in + 2 * D, e_cur,            D, 0.15f);
            if (st->has_prev) {
                const float *e_prev;
                if (m->has_q4) {
                    q4_dequant_row(&m->q4E, (int)st->prev_tok, st->e_prev_buf);
                    e_prev = st->e_prev_buf;
                } else if (m->has_q8) {
                    q8_dequant_row(&m->qE, (int)st->prev_tok, st->e_prev_buf);
                    e_prev = st->e_prev_buf;
                } else {
                    e_prev = m->E + (size_t)st->prev_tok * (size_t)D;
                }
                copy_normalized_scaled(st->q_in + 3 * D, e_prev, D, 0.10f);
            } else {
                memset(st->q_in + 3 * D, 0, (size_t)D * sizeof(float));
            }
        } else {
            float slow0_stack[2048];
            float *slow0 = (H <= 2048) ? slow0_stack : (float *)calloc((size_t)H, sizeof(float));
            if (H <= 2048) memset(slow0, 0, (size_t)H * sizeof(float));

            int ng = m->cfg.n_groups > 1 ? m->cfg.n_groups : 1;
            int hpg = H / ng;
            int hpg_slow = hpg / 2;
            int sidx = 0;
            if (hpg_slow > 0) {
                for (int g = 0; g < ng; g++) {
                    int base = g * hpg + (hpg - hpg_slow);
                    for (int k = 0; k < hpg_slow; k++) {
                        slow0[sidx]      = st->layers[0].h_t[base + k];
                        slow0[H2 + sidx] = st->layers[0].h_t[H + base + k];
                        sidx++;
                    }
                }
            } else {
                for (int k = 0; k < H2; k++) {
                    slow0[k]      = st->layers[0].h_t[H2 + k];
                    slow0[H2 + k] = st->layers[0].h_t[H + H2 + k];
                }
            }

            copy_normalized_scaled(st->q_in, slow0, H, 1.0f);
            copy_normalized_scaled(st->q_in + H, st->layers[L - 1].h_t, Dh, 0.25f);
            copy_normalized_scaled(st->q_in + H + Dh, e_cur, D, 0.15f);
            if (st->has_prev) {
                const float *e_prev;
                if (m->has_q4) {
                    q4_dequant_row(&m->q4E, (int)st->prev_tok, st->e_prev_buf);
                    e_prev = st->e_prev_buf;
                } else if (m->has_q8) {
                    q8_dequant_row(&m->qE, (int)st->prev_tok, st->e_prev_buf);
                    e_prev = st->e_prev_buf;
                } else {
                    e_prev = m->E + (size_t)st->prev_tok * (size_t)D;
                }
                copy_normalized_scaled(st->q_in + H + Dh + D, e_prev, D, 0.10f);
            } else {
                memset(st->q_in + H + Dh + D, 0, (size_t)D * sizeof(float));
            }
            if (H > 2048) free(slow0);
        }

        const int pin = m->proj_in_dim;
        const float rff_gain = 2.5f * sqrtf((float)pin);
        for (int r = 0; r < PKM_Q_DIM; r++) {
            float acc = model_dot_f(m->P_proj + (size_t)r * (size_t)pin, st->q_in, pin);
            st->q64[r] = cosf(rff_gain * acc + m->P_phase[r]);
        }

        pkm_query(&m->pkm, st->q64, st->y_pkm, &st->pkm_lookup);

        int v = 0;
#if HOPE_MODEL_SSE2
        for (; v + 3 < V; v += 4) {
            _mm_storeu_ps(st->y_total + v,
                          _mm_add_ps(_mm_loadu_ps(st->y_core + v), _mm_loadu_ps(st->y_pkm + v)));
        }
#endif
        for (; v < V; v++) {
            st->y_total[v] = st->y_core[v] + st->y_pkm[v];
        }
    } else {
        memset(st->y_pkm, 0, (size_t)V * sizeof(float));
        memcpy(st->y_total, st->y_core, (size_t)V * sizeof(float));
    }

    hope_softmax_f(st->y_total, st->probs, V);

    st->prev_tok = tok;
    st->has_prev = true;
}

void hope_forward_step(const HopeModel *m, HopeState *st,
                       uint32_t tok, bool track_traces) {
    hope_forward_step_ex(m, st, tok, track_traces, track_traces);
}

void hope_backward_step(const HopeModel *m, const HopeState *st,
                        uint16_t tok, uint16_t target_tok, float grad_scale,
                        float label_smooth, HopeGrad *g) {
    if (m->has_q8 || m->has_q4 || m->cfg.is_delta) return;
    const int V = m->cfg.vocab_size;
    const int D = m->cfg.d_model;
    const int L = m->n_layers;
    float *dy = st->tmp_v1;

    float dx_a_stack[2048], dx_b_stack[2048];
    float *dx_a = (D <= 2048) ? dx_a_stack : (float *)malloc((size_t)D * sizeof(float));
    float *dx_b = (D <= 2048) ? dx_b_stack : (float *)malloc((size_t)D * sizeof(float));

    const float tgt_hi = 1.0f - label_smooth;
    const float tgt_lo = label_smooth / (float)(V - 1);
    const float inv_cap = 1.0f / 7.0f;
    for (int v = 0; v < V; v++) {
        float tgt  = (v == (int)target_tok) ? tgt_hi : tgt_lo;
        float tc   = st->y_core[v] * inv_cap;
        float dcap = 1.0f - tc * tc;
        dy[v] = (st->probs[v] - tgt) * grad_scale * dcap;
    }

    const float *d_cur = dy;
    float *d_next = dx_a;

    if (m->cfg.tie_embeddings) {
        /* Exact backward through tied E^T and final RMSNorm */
        memset(dx_b, 0, (size_t)D * sizeof(float));
        for (int v = 0; v < V; v++) {
            float dyv = dy[v];
            if (dyv == 0.0f) continue;
            const float *ev = m->E + (size_t)v * (size_t)D;
            float *gev      = g->gE + (size_t)v * (size_t)D;
            for (int d = 0; d < D; d++) {
                gev[d]  += dyv * st->h_final[d];
                dx_b[d] += dyv * ev[d];
            }
        }
        hope_rmsnorm_bwd_f(st->h_buf[L - 1], m->final_rms, st->inv_rms_final,
                           dx_b, dx_a, g->g_final_rms, D);
        d_cur  = dx_a;
        d_next = dx_b;
    }

    for (int l = L - 1; l >= 0; l--) {
        rtrl_layer_backward_step(&m->layers[l], &st->layers[l], d_cur, &g->layers[l], d_next);
        d_cur  = d_next;
        d_next = (d_next == dx_a) ? dx_b : dx_a;
    }

    float *ge = g->gE + (size_t)tok * (size_t)D;
    for (int j = 0; j < D; j++) ge[j] += d_cur[j];

    if (D > 2048) { free(dx_a); free(dx_b); }
}

void hope_pkm_update(HopeModel *m, const HopeState *st, uint16_t target_tok) {
    const int V = m->cfg.vocab_size;
    float *err = st->tmp_v1;
    for (int v = 0; v < V; v++) {
        err[v] = (v == (int)target_tok ? 1.0f : 0.0f) - st->probs[v];
    }
    pkm_update_sparse(&m->pkm, &st->pkm_lookup, err, m->cfg.pkm_lr, m->cfg.pkm_active_wd);
}

void hope_adamw_step(HopeModel *m, const HopeGrad *g,
                     HopeOpt *opt, float lr_core, float wd, float grad_clip) {
    if (m->has_q8 || m->has_q4 || m->cfg.is_delta) return;
    opt->step++;
    HopeAdamWConfig acfg = { lr_core, 0.9f, 0.999f, 1e-8f, wd, grad_clip, opt->step };
    hope_adamw_step_f(m->E, g->gE, opt->mE, opt->vE, g->nE, &acfg, true);
    if (m->cfg.tie_embeddings && m->final_rms && g->g_final_rms) {
        hope_adamw_step_f(m->final_rms, g->g_final_rms,
                          opt->m_final_rms, opt->v_final_rms,
                          (size_t)m->cfg.d_model, &acfg, false);
    }
    for (int l = 0; l < m->n_layers; l++) {
        rtrl_layer_adamw_step(&m->layers[l], &g->layers[l], opt->mL[l], opt->vL[l], &acfg);
    }
}

void hope_eval_stream(const HopeModel *m, const uint16_t *tokens, size_t n_tokens,
                      double *unified_ppl, double *unified_acc,
                      double *core_ppl, double *core_acc, int *nans_out) {
    HopeState st;
    hope_state_init(&st, m);
    hope_state_reset(&st);

    const int V = m->cfg.vocab_size;
    float *core_probs = st.tmp_v1;
    double u_nll = 0.0, c_nll = 0.0;
    size_t u_ok = 0, c_ok = 0, count = 0;
    int nans = 0;

    for (size_t i = 0; i + 1 < n_tokens; i++) {
        uint16_t tok = tokens[i];
        uint16_t tgt = tokens[i + 1];
        hope_forward_step(m, &st, tok, false);

        if (!isfinite(st.probs[tgt]) || !isfinite(st.y_core[tgt])) {
            nans++;
            continue;
        }

        double pu = st.probs[tgt] > 1e-12f ? (double)st.probs[tgt] : 1e-12;
        u_nll += -log(pu);
        int pred_u = 0;
        for (int v = 1; v < V; v++) if (st.y_total[v] > st.y_total[pred_u]) pred_u = v;
        if (pred_u == (int)tgt) u_ok++;

        hope_softmax_f(st.y_core, core_probs, V);
        double pc = core_probs[tgt] > 1e-12f ? (double)core_probs[tgt] : 1e-12;
        c_nll += -log(pc);
        int pred_c = 0;
        for (int v = 1; v < V; v++) if (st.y_core[v] > st.y_core[pred_c]) pred_c = v;
        if (pred_c == (int)tgt) c_ok++;

        count++;
    }

    hope_state_free(&st);
    if (count == 0) count = 1;
    if (unified_ppl) *unified_ppl = exp(u_nll / (double)count);
    if (unified_acc) *unified_acc = 100.0 * (double)u_ok / (double)count;
    if (core_ppl)    *core_ppl    = exp(c_nll / (double)count);
    if (core_acc)    *core_acc    = 100.0 * (double)c_ok / (double)count;
    if (nans_out)    *nans_out    = nans;
}

void hope_live_learn_stream(HopeModel *m, HopeState *st,
                            HopeGrad *g, HopeOpt *opt,
                            const uint16_t *tokens, size_t n_tokens, float lr_core) {
    if (n_tokens < 2) return;
    bool update_core = (!m->has_q8 && !m->has_q4 && !m->cfg.is_delta
                        && g != NULL && opt != NULL && lr_core > 0.0f);
    hope_state_reset(st);
    if (update_core) {
        hope_grad_zero(g);
        if (g->g_final_rms) memset(g->g_final_rms, 0, (size_t)m->cfg.d_model * sizeof(float));
    }

    float inv_n = 1.0f / (float)(n_tokens - 1);
    for (size_t i = 0; i + 1 < n_tokens; i++) {
        uint16_t tok = tokens[i];
        uint16_t tgt = tokens[i + 1];
        /* Track RTRL traces ONLY when updating Core; always compute PKM lookup for sparse update */
        hope_forward_step_ex(m, st, tok, update_core, true);
        if (update_core) {
            hope_backward_step(m, st, tok, tgt, inv_n, 0.0f, g);
        }
        hope_pkm_update(m, st, tgt);
    }

    if (update_core) {
        float batch_ratio = (float)(n_tokens - 1) / 1024.0f;
        if (batch_ratio > 1.0f) batch_ratio = 1.0f;
        hope_adamw_step(m, g, opt, lr_core * batch_ratio, 0.0f, 1.0f);
    }
}

typedef struct {
    int   id;
    float p;
} ProbIdx;

static int cmp_prob_desc(const void *a, const void *b) {
    float pa = ((const ProbIdx *)a)->p;
    float pb = ((const ProbIdx *)b)->p;
    return (pb > pa) - (pb < pa);
}

size_t hope_generate_u32(const HopeModel *m, HopeState *st,
                         const uint32_t *prompt_ids, size_t prompt_len,
                         uint32_t *gen_ids, size_t max_new_tokens,
                         float temperature, float top_p, float rep_penalty,
                         HopeRng *rng) {
    hope_state_reset(st);
    for (size_t i = 0; i < prompt_len; i++) {
        hope_forward_step(m, st, prompt_ids[i], false);
    }

    const int V = m->cfg.vocab_size;
    float *scaled = st->tmp_v1;
    float *probs  = st->tmp_v2;
    ProbIdx *sorted = (top_p > 0.0f && top_p < 0.999f)
                    ? (ProbIdx *)malloc((size_t)V * sizeof(ProbIdx)) : NULL;

    uint32_t recent[64];
    int recent_n = 0;

    size_t out_n = 0;
    for (size_t t = 0; t < max_new_tokens; t++) {
        memcpy(scaled, st->y_total, (size_t)V * sizeof(float));

        /* Apply repetition penalty once per unique token over recent 64 GENERATED tokens */
        if (rep_penalty > 1.001f && recent_n > 0) {
            for (int r = 0; r < recent_n; r++) {
                uint32_t rt = recent[r];
                int dup = 0;
                for (int prev = 0; prev < r; prev++) {
                    if (recent[prev] == rt) { dup = 1; break; }
                }
                if (!dup && rt < (uint32_t)V) {
                    if (scaled[rt] > 0.0f) scaled[rt] /= rep_penalty;
                    else                   scaled[rt] *= rep_penalty;
                }
            }
        }

        uint32_t next_tok = 0;
        if (temperature <= 1e-3f || !rng) {
            int best = 0;
            for (int v = 1; v < V; v++) {
                if (scaled[v] > scaled[best]) best = v;
            }
            next_tok = (uint32_t)best;
        } else {
            float inv_t = 1.0f / temperature;
            for (int v = 0; v < V; v++) scaled[v] *= inv_t;
            hope_softmax_f(scaled, probs, V);

            if (sorted) {
                int ns = 0;
                for (int v = 0; v < V; v++) {
                    if (probs[v] >= 1e-5f) {
                        sorted[ns].id = v;
                        sorted[ns].p  = probs[v];
                        ns++;
                    }
                }
                if (ns == 0) {
                    int best = 0;
                    for (int v = 1; v < V; v++) if (probs[v] > probs[best]) best = v;
                    next_tok = (uint32_t)best;
                } else {
                    qsort(sorted, (size_t)ns, sizeof(ProbIdx), cmp_prob_desc);
                    float cum = 0.0f;
                    int cut = ns;
                    for (int v = 0; v < ns; v++) {
                        cum += sorted[v].p;
                        if (cum >= top_p) { cut = v + 1; break; }
                    }
                    float u = hope_rng_uniform_f(rng) * cum;
                    float cdf = 0.0f;
                    int pick = sorted[0].id;
                    for (int v = 0; v < cut; v++) {
                        cdf += sorted[v].p;
                        if (u <= cdf) { pick = sorted[v].id; break; }
                    }
                    next_tok = (uint32_t)pick;
                }
            } else {
                float u = hope_rng_uniform_f(rng);
                float cdf = 0.0f;
                int pick = V - 1;
                for (int v = 0; v < V; v++) {
                    cdf += probs[v];
                    if (u <= cdf) { pick = v; break; }
                }
                next_tok = (uint32_t)pick;
            }
        }

        if (m->bpe.is_gpt2_bpe && next_tok == m->bpe.eos_id) break;
        gen_ids[out_n++] = next_tok;
        if (recent_n < 64) {
            recent[recent_n++] = next_tok;
        } else {
            memmove(recent, recent + 1, 63 * sizeof(uint32_t));
            recent[63] = next_tok;
        }
        hope_forward_step(m, st, next_tok, false);
    }

    free(sorted);
    return out_n;
}

size_t hope_generate_ex(const HopeModel *m, HopeState *st,
                        const uint16_t *prompt_ids, size_t prompt_len,
                        uint16_t *gen_ids, size_t max_new_tokens,
                        float temperature, float top_p, float rep_penalty,
                        HopeRng *rng) {
    uint32_t *p32 = (prompt_len > 0) ? (uint32_t *)malloc(prompt_len * sizeof(uint32_t)) : NULL;
    uint32_t *g32 = (max_new_tokens > 0) ? (uint32_t *)malloc(max_new_tokens * sizeof(uint32_t)) : NULL;
    if ((prompt_len > 0 && !p32) || (max_new_tokens > 0 && !g32)) {
        free(p32); free(g32);
        return 0;
    }
    for (size_t i = 0; i < prompt_len; i++) p32[i] = (uint32_t)prompt_ids[i];
    size_t n = hope_generate_u32(m, st, p32, prompt_len, g32, max_new_tokens,
                                 temperature, top_p, rep_penalty, rng);
    for (size_t i = 0; i < n; i++) gen_ids[i] = (uint16_t)g32[i];
    free(p32);
    free(g32);
    return n;
}

size_t hope_generate(const HopeModel *m, HopeState *st,
                     const uint16_t *prompt_ids, size_t prompt_len,
                     uint16_t *gen_ids, size_t max_new_tokens,
                     float temperature, HopeRng *rng) {
    return hope_generate_ex(m, st, prompt_ids, prompt_len, gen_ids, max_new_tokens,
                            temperature, 1.0f, 1.0f, rng);
}

/* ============================================================================
 * Pathway B: Native Zero-Dependency Semantic Episodic Memory (HOPE v0.7)
 * ============================================================================ */
static void hope_hippo_extract_feat(const HopeModel *m, HopeState *st,
                                    const uint32_t *toks, size_t n_toks, float *feat) {
    const int D = m->cfg.d_model;
    const int Din = m->hippo.d_in;
    int mid = m->hippo.mid_layer;
    if (mid < 0) mid = 0;
    if (mid >= m->n_layers) mid = m->n_layers - 1;
    if (!m->cfg.tie_embeddings && mid >= m->n_layers - 1 && m->n_layers > 1) mid = m->n_layers - 2;

    memset(feat, 0, (size_t)Din * sizeof(float));
    const bool use_3d = (Din >= 3 * D);
    hope_state_reset(st);
    if (n_toks > 0) {
        for (size_t t = 0; t < n_toks; t++) {
            uint32_t tok = toks[t];
            if (tok >= (uint32_t)m->cfg.vocab_size) tok = 0;
            const float *e_cur;
            if (m->has_q4) {
                q4_dequant_row(&m->q4E, (int)tok, st->e_cur_buf);
                e_cur = st->e_cur_buf;
            } else if (m->has_q8) {
                q8_dequant_row(&m->qE, (int)tok, st->e_cur_buf);
                e_cur = st->e_cur_buf;
            } else {
                e_cur = m->E + (size_t)tok * (size_t)D;
            }
            if (use_3d) {
                for (int d = 0; d < D; d++) feat[d] += e_cur[d];
            }
            const float *x_in = e_cur;
            for (int l = 0; l <= mid; l++) {
                if (m->cfg.is_delta) {
                    delta_layer_forward(&m->dlayers[l], &st->dlayers[l], x_in, st->h_buf[l]);
                } else {
                    rtrl_layer_forward(&m->layers[l], &st->layers[l], x_in, st->h_buf[l], false);
                }
                x_in = st->h_buf[l];
            }
            const float *hm = st->h_buf[mid];
            float *dst_hm = use_3d ? (feat + D) : feat;
            for (int d = 0; d < D; d++) dst_hm[d] += hm[d];
        }
        float inv_n = 1.0f / (float)n_toks;
        const float *h_last = st->h_buf[mid];
        if (use_3d) {
            for (int d = 0; d < D; d++) {
                feat[d]         *= inv_n;
                feat[D + d]     *= inv_n;
                feat[2 * D + d]  = h_last[d];
            }
        } else {
            for (int d = 0; d < D; d++) {
                feat[d]     *= inv_n;
                feat[D + d]  = h_last[d];
            }
        }
    }
}

void hope_encode_hippo_key_u32(const HopeModel *m, HopeState *st,
                               const uint32_t *toks, size_t n_toks, float *key64_out) {
    const int Din = m->hippo.d_in;
    float feat_stack[6144];
    float *feat = (Din <= 6144) ? feat_stack : (float *)malloc((size_t)Din * sizeof(float));
    hope_hippo_extract_feat(m, st, toks, n_toks, feat);
    hippo_project_key(&m->hippo, feat, key64_out);
    if (Din > 6144) free(feat);
}

void hope_encode_hippo_key(const HopeModel *m, HopeState *st,
                           const uint16_t *toks, size_t n_toks, float *key64_out) {
    if (n_toks == 0 || !toks) {
        hope_encode_hippo_key_u32(m, st, NULL, 0, key64_out);
        return;
    }
    uint32_t tmp_stack[256] = {0};
    uint32_t *tmp = (n_toks <= 256) ? tmp_stack : (uint32_t *)malloc(n_toks * sizeof(uint32_t));
    if (!tmp) return;
    for (size_t i = 0; i < n_toks; i++) tmp[i] = (uint32_t)toks[i];
    hope_encode_hippo_key_u32(m, st, tmp, n_toks, key64_out);
    if (n_toks > 256) free(tmp);
}

int hope_hippo_learn_text(HopeModel *m, HopeState *st, const char *text, bool *was_overwrite_out) {
    if (!m || !st || !text || !text[0]) return -1;
    uint32_t toks[256];
    size_t n = bpe_encode_u32(&m->bpe, (const uint8_t *)text, strlen(text), toks, 256);
    if (n == 0) return -1;
    if (n > HIPPO_MAX_TOKS) n = HIPPO_MAX_TOKS;
    float key64[HIPPO_KEY_DIM];
    hope_encode_hippo_key_u32(m, st, toks, n, key64);
    return hippo_store_u32(&m->hippo, key64, toks, (uint16_t)n, was_overwrite_out);
}

int hope_hippo_maybe_auto_learn(HopeModel *m, HopeState *st, const char *text,
                                bool *was_overwrite_out, float *prob_out) {
    if (prob_out) *prob_out = 0.0f;
    if (!m || !st || !text || !text[0] || !m->hippo.enabled || !m->hippo.has_write_gate) return -1;
    uint32_t toks[256];
    size_t n = bpe_encode_u32(&m->bpe, (const uint8_t *)text, strlen(text), toks, 256);
    if (n < 3) return -1;
    if (n > HIPPO_MAX_TOKS) n = HIPPO_MAX_TOKS;
    const int Din = m->hippo.d_in;
    float feat_stack[6144];
    float *feat = (Din <= 6144) ? feat_stack : (float *)malloc((size_t)Din * sizeof(float));
    hope_hippo_extract_feat(m, st, toks, n, feat);
    float p = hippo_score_write(&m->hippo, feat);
    if (prob_out) *prob_out = p;
    int rc = -1;
    if (p >= m->hippo.write_thresh) {
        float key64[HIPPO_KEY_DIM];
        hippo_project_key(&m->hippo, feat, key64);
        rc = hippo_store_u32(&m->hippo, key64, toks, (uint16_t)n, was_overwrite_out);
    }
    if (Din > 6144) free(feat);
    return rc;
}

static void advance_snprintf_pos(size_t *pos, size_t cap, int w) {
    if (w <= 0 || *pos >= cap - 1) return;
    if ((size_t)w >= cap - *pos) *pos = cap - 1;
    else                         *pos += (size_t)w;
}

int hope_hippo_format_prompt_ex(const HopeModel *m, HopeState *st,
                                const char *user_msg, bool is_continuation,
                                char *prompt_out, size_t prompt_cap) {
    if (!m || !st || !user_msg || !prompt_out || prompt_cap == 0) return 0;

    int n_matches = 0;
    HippoMatch matches[2];
    if (m->hippo.enabled && m->hippo.n_episodes > 0) {
        uint32_t qtoks[256];
        size_t qn = bpe_encode_u32(&m->bpe, (const uint8_t *)user_msg, strlen(user_msg), qtoks, 256);
        if (qn > 0) {
            float key64[HIPPO_KEY_DIM];
            hope_encode_hippo_key_u32(m, st, qtoks, qn, key64);
            n_matches = hippo_query(&m->hippo, key64, 2, matches);
        }
    }

    if (m->bpe.is_gpt2_bpe) {
        /* ChatML format for SmolLM2-distilled Hope v0.8+ */
        size_t pos = 0;
        if (n_matches <= 0) {
            if (is_continuation) {
                snprintf(prompt_out, prompt_cap,
                         "<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n",
                         user_msg);
            } else {
                snprintf(prompt_out, prompt_cap,
                         "<|im_start|>system\nYou are Hope, a concise and helpful offline AI assistant.<|im_end|>\n"
                         "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n", user_msg);
            }
            return 0;
        }
        int w;
        if (is_continuation) {
            /* Inject Memory cleanly inside the user turn (no OOD mid-conversation system block!) */
            w = snprintf(prompt_out + pos, prompt_cap - pos,
                         "<|im_end|>\n<|im_start|>user\nMemory:\n");
        } else {
            w = snprintf(prompt_out + pos, prompt_cap - pos,
                         "<|im_start|>system\nYou are Hope, a concise and helpful offline AI assistant. "
                         "Use these memory facts if relevant; if facts conflict, trust the higher timestamp [t].\nMemory:\n");
        }
        advance_snprintf_pos(&pos, prompt_cap, w);
        for (int i = 0; i < n_matches; i++) {
            const HippoEpisode *ep = &m->hippo.episodes[matches[i].idx];
            uint8_t dec[1024];
            size_t dlen = bpe_decode_u32(&m->bpe, ep->toks, ep->n_toks, dec, sizeof(dec) - 1);
            dec[dlen] = 0;
            while (dlen > 0 && (dec[dlen - 1] == '\n' || dec[dlen - 1] == '\r')) dec[--dlen] = 0;
            w = snprintf(prompt_out + pos, prompt_cap - pos, "[t=%llu] %s\n",
                         (unsigned long long)ep->timestamp, (const char *)dec);
            advance_snprintf_pos(&pos, prompt_cap, w);
        }
        if (is_continuation) {
            w = snprintf(prompt_out + pos, prompt_cap - pos,
                         "\n%s<|im_end|>\n<|im_start|>assistant\n", user_msg);
        } else {
            w = snprintf(prompt_out + pos, prompt_cap - pos,
                         "<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n", user_msg);
        }
        advance_snprintf_pos(&pos, prompt_cap, w);
        return n_matches;
    }

    if (n_matches <= 0) {
        snprintf(prompt_out, prompt_cap, is_continuation ? "\nUser: %s\nAssistant:" : "User: %s\nAssistant:", user_msg);
        return 0;
    }

    size_t pos = 0;
    int w;
    if (is_continuation) {
        w = snprintf(prompt_out + pos, prompt_cap - pos, "\nMemory:\n");
        advance_snprintf_pos(&pos, prompt_cap, w);
        for (int i = 0; i < n_matches; i++) {
            const HippoEpisode *ep = &m->hippo.episodes[matches[i].idx];
            uint8_t dec[1024];
            size_t dlen = bpe_decode_u32(&m->bpe, ep->toks, ep->n_toks, dec, sizeof(dec) - 1);
            dec[dlen] = 0;
            while (dlen > 0 && (dec[dlen - 1] == '\n' || dec[dlen - 1] == '\r')) dec[--dlen] = 0;
            w = snprintf(prompt_out + pos, prompt_cap - pos, "[t=%llu] %s\n",
                         (unsigned long long)ep->timestamp, (const char *)dec);
            advance_snprintf_pos(&pos, prompt_cap, w);
        }
        w = snprintf(prompt_out + pos, prompt_cap - pos, "User: %s\nAssistant:", user_msg);
        advance_snprintf_pos(&pos, prompt_cap, w);
        return n_matches;
    }

    /* Recurrent-optimal single-turn layout: place retrieved Memory immediately before Assistant: */
    w = snprintf(prompt_out + pos, prompt_cap - pos, "User: %s\nMemory:\n", user_msg);
    advance_snprintf_pos(&pos, prompt_cap, w);
    for (int i = 0; i < n_matches; i++) {
        const HippoEpisode *ep = &m->hippo.episodes[matches[i].idx];
        uint8_t dec[1024];
        size_t dlen = bpe_decode_u32(&m->bpe, ep->toks, ep->n_toks, dec, sizeof(dec) - 1);
        dec[dlen] = 0;
        while (dlen > 0 && (dec[dlen - 1] == '\n' || dec[dlen - 1] == '\r')) dec[--dlen] = 0;
        w = snprintf(prompt_out + pos, prompt_cap - pos, "[t=%llu] %s\n",
                     (unsigned long long)ep->timestamp, (const char *)dec);
        advance_snprintf_pos(&pos, prompt_cap, w);
    }
    w = snprintf(prompt_out + pos, prompt_cap - pos, "Assistant:");
    advance_snprintf_pos(&pos, prompt_cap, w);
    return n_matches;
}

int hope_hippo_format_prompt(const HopeModel *m, HopeState *st,
                             const char *user_msg, char *prompt_out, size_t prompt_cap) {
    return hope_hippo_format_prompt_ex(m, st, user_msg, false, prompt_out, prompt_cap);
}

/* ============================================================================
 * Checkpoint Serialization:
 *   - Writes HOPECOR8 for hybrid/GQA/u32 models, HOPECOR7 for legacy Delta, HOPECOR6 for RTRL
 *   - Loads HOPECOR8, HOPECOR7, HOPECOR6, and legacy HOPECOR4 seamlessly
 * ============================================================================ */
static const char CKPT_MAGIC_V4[8] = { 'H','O','P','E','C','O','R','4' };
static const char CKPT_MAGIC_V6[8] = { 'H','O','P','E','C','O','R','6' };
static const char CKPT_MAGIC_V7[8] = { 'H','O','P','E','C','O','R','7' };
static const char CKPT_MAGIC_V8[8] = { 'H','O','P','E','C','O','R','8' };

typedef struct {
    int   vocab_size;
    int   d_model;
    int   h_dim;
    int   d_ff;
    int   n_layers;
    int   n_groups;
    float pkm_tau;
    float pkm_clip;
    float pkm_lr;
    float pkm_active_wd;
    uint64_t seed;
} HopeConfigV4;

typedef struct {
    int   vocab_size;
    int   d_model;
    int   h_dim;
    int   d_ff;
    int   n_layers;
    int   n_groups;
    int   conv_k;
    bool  tie_embeddings;
    float pkm_tau;
    float pkm_clip;
    float pkm_lr;
    float pkm_active_wd;
    uint64_t seed;
} HopeConfigV6;

typedef struct {
    int   vocab_size;
    int   d_model;
    int   h_dim;
    int   d_ff;
    int   n_layers;
    int   n_groups;
    int   conv_k;
    bool  tie_embeddings;
    float pkm_tau;
    float pkm_clip;
    float pkm_lr;
    float pkm_active_wd;
    uint64_t seed;
    bool  is_delta;
    int   n_heads;
    int   head_dim;
    float rms_eps;
    float softcap;
} HopeConfigV7;

int hope_model_save(const HopeModel *m, const char *path) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;

    int ok = 1;
    uint32_t flags = (m->has_q8 ? 1U : 0U)
                   | (m->hippo.enabled ? 2U : 0U)
                   | (m->has_q4 ? 4U : 0U);
    bool use_v8 = m->cfg.is_delta && (m->cfg.swa_every > 0 ||
                                      m->cfg.n_kv_heads != m->cfg.n_heads ||
                                      m->cfg.vocab_size > 65535);
    if (use_v8) {
        ok &= (fwrite(CKPT_MAGIC_V8, 1, 8, fp) == 8);
        ok &= (fwrite(&flags, sizeof(uint32_t), 1, fp) == 1);
        ok &= (fwrite(&m->cfg, sizeof(m->cfg), 1, fp) == 1);
    } else if (m->cfg.is_delta) {
        HopeConfigV7 v7;
        memset(&v7, 0, sizeof(v7));
        v7.vocab_size     = m->cfg.vocab_size;
        v7.d_model        = m->cfg.d_model;
        v7.h_dim          = m->cfg.h_dim;
        v7.d_ff           = m->cfg.d_ff;
        v7.n_layers       = m->cfg.n_layers;
        v7.n_groups       = m->cfg.n_groups;
        v7.conv_k         = m->cfg.conv_k;
        v7.tie_embeddings = m->cfg.tie_embeddings;
        v7.pkm_tau        = m->cfg.pkm_tau;
        v7.pkm_clip       = m->cfg.pkm_clip;
        v7.pkm_lr         = m->cfg.pkm_lr;
        v7.pkm_active_wd  = m->cfg.pkm_active_wd;
        v7.seed           = m->cfg.seed;
        v7.is_delta       = m->cfg.is_delta;
        v7.n_heads        = m->cfg.n_heads;
        v7.head_dim       = m->cfg.head_dim;
        v7.rms_eps        = m->cfg.rms_eps;
        v7.softcap        = m->cfg.softcap;
        ok &= (fwrite(CKPT_MAGIC_V7, 1, 8, fp) == 8);
        ok &= (fwrite(&flags, sizeof(uint32_t), 1, fp) == 1);
        ok &= (fwrite(&v7, sizeof(v7), 1, fp) == 1);
    } else {
        HopeConfigV6 v6;
        memset(&v6, 0, sizeof(v6));
        v6.vocab_size     = m->cfg.vocab_size;
        v6.d_model        = m->cfg.d_model;
        v6.h_dim          = m->cfg.h_dim;
        v6.d_ff           = m->cfg.d_ff;
        v6.n_layers       = m->cfg.n_layers;
        v6.n_groups       = m->cfg.n_groups;
        v6.conv_k         = m->cfg.conv_k;
        v6.tie_embeddings = m->cfg.tie_embeddings;
        v6.pkm_tau        = m->cfg.pkm_tau;
        v6.pkm_clip       = m->cfg.pkm_clip;
        v6.pkm_lr         = m->cfg.pkm_lr;
        v6.pkm_active_wd  = m->cfg.pkm_active_wd;
        v6.seed           = m->cfg.seed;
        ok &= (fwrite(CKPT_MAGIC_V6, 1, 8, fp) == 8);
        ok &= (fwrite(&flags, sizeof(uint32_t), 1, fp) == 1);
        ok &= (fwrite(&v6, sizeof(v6), 1, fp) == 1);
    }
    ok &= (bpe_save(&m->bpe, fp) == 0);

    size_t nE = (size_t)m->cfg.vocab_size * (size_t)m->cfg.d_model;
    size_t nP = (size_t)PKM_Q_DIM * (size_t)m->proj_in_dim;

    if (m->has_q4) {
        ok &= (q4_matrix_save(&m->q4E, fp) == 0);
    } else if (m->has_q8) {
        ok &= (q8_matrix_save(&m->qE, fp) == 0);
    } else {
        ok &= (fwrite(m->E, sizeof(float), nE, fp) == nE);
    }
    if (m->cfg.tie_embeddings) {
        ok &= (fwrite(m->final_rms, sizeof(float), (size_t)m->cfg.d_model, fp)
               == (size_t)m->cfg.d_model);
    }
    for (int l = 0; l < m->n_layers && ok; l++) {
        if (m->cfg.is_delta) {
            ok &= (delta_layer_save_ex(&m->dlayers[l], fp, use_v8) == 0);
        } else if (m->has_q4) {
            ok &= (rtrl_layer_save_q4(&m->layers[l], fp) == 0);
        } else if (m->has_q8) {
            ok &= (rtrl_layer_save_q8(&m->layers[l], fp) == 0);
        } else {
            ok &= (fwrite(m->layers[l].param_buf, sizeof(float), m->layers[l].num_params, fp)
                   == m->layers[l].num_params);
        }
    }
    ok &= (fwrite(m->P_proj,  sizeof(float), nP,        fp) == nP);
    ok &= (fwrite(m->P_phase, sizeof(float), PKM_Q_DIM, fp) == PKM_Q_DIM);
    ok &= (pkm_save_sparse(&m->pkm, fp) == 0);
    if (ok && m->hippo.enabled) {
        ok &= (hippo_save(&m->hippo, fp) == 0);
    }

    fclose(fp);
    return ok ? 0 : -1;
}

int hope_model_load(HopeModel *m, const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;

    char magic[8];
    if (fread(magic, 1, 8, fp) != 8) { fclose(fp); return -1; }
    int is_v8 = (memcmp(magic, CKPT_MAGIC_V8, 8) == 0);
    int is_v7 = (memcmp(magic, CKPT_MAGIC_V7, 8) == 0);
    int is_v6 = (memcmp(magic, CKPT_MAGIC_V6, 8) == 0);
    int is_v4 = (memcmp(magic, CKPT_MAGIC_V4, 8) == 0);
    if (!is_v8 && !is_v7 && !is_v6 && !is_v4) { fclose(fp); return -1; }

    uint32_t flags = 0;
    HopeConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    if (is_v8) {
        if (fread(&flags, sizeof(uint32_t), 1, fp) != 1 ||
            fread(&cfg, sizeof(cfg), 1, fp) != 1) {
            fclose(fp); return -1;
        }
    } else if (is_v7) {
        HopeConfigV7 v7;
        if (fread(&flags, sizeof(uint32_t), 1, fp) != 1 ||
            fread(&v7, sizeof(v7), 1, fp) != 1) {
            fclose(fp); return -1;
        }
        cfg.vocab_size     = v7.vocab_size;
        cfg.d_model        = v7.d_model;
        cfg.h_dim          = v7.h_dim;
        cfg.d_ff           = v7.d_ff;
        cfg.n_layers       = v7.n_layers;
        cfg.n_groups       = v7.n_groups;
        cfg.conv_k         = v7.conv_k;
        cfg.tie_embeddings = v7.tie_embeddings;
        cfg.pkm_tau        = v7.pkm_tau;
        cfg.pkm_clip       = v7.pkm_clip;
        cfg.pkm_lr         = v7.pkm_lr;
        cfg.pkm_active_wd  = v7.pkm_active_wd;
        cfg.seed           = v7.seed;
        cfg.is_delta       = v7.is_delta;
        cfg.n_heads        = v7.n_heads;
        cfg.n_kv_heads     = v7.n_heads;
        cfg.head_dim       = v7.head_dim;
        cfg.rms_eps        = v7.rms_eps;
        cfg.softcap        = v7.softcap;
    } else if (is_v6) {
        HopeConfigV6 v6;
        if (fread(&flags, sizeof(uint32_t), 1, fp) != 1 ||
            fread(&v6, sizeof(v6), 1, fp) != 1) {
            fclose(fp); return -1;
        }
        cfg.vocab_size     = v6.vocab_size;
        cfg.d_model        = v6.d_model;
        cfg.h_dim          = v6.h_dim;
        cfg.d_ff           = v6.d_ff;
        cfg.n_layers       = v6.n_layers;
        cfg.n_groups       = v6.n_groups;
        cfg.conv_k         = v6.conv_k;
        cfg.tie_embeddings = v6.tie_embeddings;
        cfg.pkm_tau        = v6.pkm_tau;
        cfg.pkm_clip       = v6.pkm_clip;
        cfg.pkm_lr         = v6.pkm_lr;
        cfg.pkm_active_wd  = v6.pkm_active_wd;
        cfg.seed           = v6.seed;
    } else {
        HopeConfigV4 v4;
        if (fread(&v4, sizeof(v4), 1, fp) != 1) { fclose(fp); return -1; }
        cfg.vocab_size     = v4.vocab_size;
        cfg.d_model        = v4.d_model;
        cfg.h_dim          = v4.h_dim;
        cfg.d_ff           = v4.d_ff;
        cfg.n_layers       = v4.n_layers;
        cfg.n_groups       = v4.n_groups;
        cfg.conv_k         = 0;
        cfg.tie_embeddings = false;
        cfg.pkm_tau        = v4.pkm_tau;
        cfg.pkm_clip       = v4.pkm_clip;
        cfg.pkm_lr         = v4.pkm_lr;
        cfg.pkm_active_wd  = v4.pkm_active_wd;
        cfg.seed           = v4.seed;
    }

    bool is_q4_load = ((is_v8 || is_v7 || is_v6) && (flags & 4U) != 0U);
    bool is_q8_load = (!is_q4_load && (is_v8 || is_v7 || is_v6) && (flags & 1U) != 0U);
    if (hope_model_init_internal(m, &cfg, is_q8_load || is_q4_load) != 0) { fclose(fp); return -1; }

    int ok = 1;
    bpe_free(&m->bpe);
    ok &= (bpe_load(&m->bpe, fp) == 0);

    size_t nE = (size_t)m->cfg.vocab_size * (size_t)m->cfg.d_model;
    size_t nP = (size_t)PKM_Q_DIM * (size_t)m->proj_in_dim;

    if (is_q4_load) {
        ok &= (q4_matrix_load(&m->q4E, fp) == 0);
        m->has_q4 = ok ? true : false;
    } else if (is_q8_load) {
        ok &= (q8_matrix_load(&m->qE, fp) == 0);
        m->has_q8 = ok ? true : false;
    } else {
        ok &= (fread(m->E, sizeof(float), nE, fp) == nE);
    }

    if (m->cfg.tie_embeddings) {
        ok &= (fread(m->final_rms, sizeof(float), (size_t)m->cfg.d_model, fp)
               == (size_t)m->cfg.d_model);
    }

    for (int l = 0; l < m->n_layers && ok; l++) {
        if (m->cfg.is_delta) {
            ok &= (delta_layer_load_v8(&m->dlayers[l], fp,
                                       is_q4_load ? 2 : (is_q8_load ? 1 : 0),
                                       is_v8 != 0) == 0);
        } else if (is_q4_load) {
            ok &= (rtrl_layer_load_q4(&m->layers[l], fp) == 0);
        } else if (is_q8_load) {
            ok &= (rtrl_layer_load_q8(&m->layers[l], fp) == 0);
        } else {
            ok &= (fread(m->layers[l].param_buf, sizeof(float), m->layers[l].num_params, fp)
                   == m->layers[l].num_params);
        }
    }

    ok &= (fread(m->P_proj,  sizeof(float), nP,        fp) == nP);
    ok &= (fread(m->P_phase, sizeof(float), PKM_Q_DIM, fp) == PKM_Q_DIM);
    if (is_v6 || is_v7 || is_v8) {
        ok &= (pkm_load_sparse(&m->pkm, fp) == 0);
        if (ok && (flags & 2U)) {
            ok &= (hippo_load(&m->hippo, fp) == 0);
        }
    } else {
        ok &= (pkm_load_legacy_v4(&m->pkm, fp) == 0);
    }

    fclose(fp);
    if (!ok) {
        hope_model_free(m);
        return -1;
    }
    return 0;
}
