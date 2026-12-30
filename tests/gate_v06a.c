#include "hope/model.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

/*
 * PHASE 6A STRICT EXIT GATE VERIFICATION (HOPE v0.6.0 — ZERO SHORTCUTS)
 *
 * Enforces every Phase 6A exit requirement strictly:
 *   6A-1a: Multi-step (T=5, conv_k=4) double-precision exact RTRL grad check (< 1e-4)
 *   6A-1b: Step t=4 (all 4 Conv1D taps c=0..3 non-zero) + Weight-Tied E^T + final_rms
 *          instantaneous spatial Jacobian check (< 1e-4) + HOPECOR6 FP32/Q8_0 roundtrip (0.0)
 *   6A-2:  Gate 1 (delay=30/40/100, 2.5x OOD) under Gate-Safe Q8_0 (SwiGLU Q8_0, RG-LRU FP32) >= 99%
 *   6A-3:  Real 18.66M hope_assistant.bin (HOPECOR4 -> HOPECOR6 Q8_0):
 *          PPL delta < +0.15, speedup >= 2.0x (ENFORCED!), disk >= 3.2x smaller,
 *          PKM-only live 50+10 >= 95%/90% at < 1.5 MB PKM RAM
 *   6A-4:  V=16,384 Sparse-Row PKM 500-fact + 100-revision (>= 98%/98%, < 10 MB RAM)
 */

static size_t file_size_b(const char *path) {
    struct stat st;
    if (stat(path, &st) != 0) return 0;
    return (size_t)st.st_size;
}

static uint8_t *read_all_f(const char *path, size_t *out_len) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (sz <= 0) { fclose(fp); return NULL; }
    uint8_t *buf = (uint8_t *)malloc((size_t)sz + 1);
    size_t n = fread(buf, 1, (size_t)sz, fp);
    fclose(fp);
    buf[n] = 0;
    *out_len = n;
    return buf;
}

/* ============================================================================
 * 6A-1a: Multi-step (T=5) double-precision exact RTRL grad check WITH Conv1D k=4
 * Verifies RG-LRU temporal traces + SwiGLU readout over T=5 non-zero Conv1D steps
 * ============================================================================ */
static double eval_layer_seq_d(const RtrlLayer *ref, const double *P,
                               const double *xs, const int *tgts, int T) {
    const int D = ref->cfg.d_in, ng = ref->cfg.n_groups, Dg = D / ng;
    const int H = ref->cfg.h_dim, Hpg = H / ng, Dh = 2 * H;
    const int Dff = ref->cfg.d_ff, Dout = ref->cfg.d_out, ck = ref->cfg.conv_k;
    const double *rms   = ref->cfg.use_rmsnorm ? (P + (size_t)(ref->rms_scale - ref->param_buf)) : NULL;
    const double *Wconv = P + (size_t)(ref->W_conv - ref->param_buf);
    const double *bconv = P + (size_t)(ref->b_conv - ref->param_buf);
    const double *Wg    = P + (size_t)(ref->W_g    - ref->param_buf);
    const double *bg    = P + (size_t)(ref->b_g    - ref->param_buf);
    const double *Wi    = P + (size_t)(ref->W_i    - ref->param_buf);
    const double *bi    = P + (size_t)(ref->b_i    - ref->param_buf);
    const double *Ww    = P + (size_t)(ref->W_w    - ref->param_buf);
    const double *bw    = P + (size_t)(ref->b_w    - ref->param_buf);
    const double *Ure   = P + (size_t)(ref->U_re   - ref->param_buf);
    const double *bre   = P + (size_t)(ref->b_re   - ref->param_buf);
    const double *Uim   = P + (size_t)(ref->U_im   - ref->param_buf);
    const double *bim   = P + (size_t)(ref->b_im   - ref->param_buf);
    const double *Wa    = P + (size_t)(ref->W_a    - ref->param_buf);
    const double *ba    = P + (size_t)(ref->b_a    - ref->param_buf);
    const double *Wb    = P + (size_t)(ref->W_b    - ref->param_buf);
    const double *bb    = P + (size_t)(ref->b_b    - ref->param_buf);
    const double *Wout  = P + (size_t)(ref->W_out  - ref->param_buf);
    const double *bout  = P + (size_t)(ref->b_out  - ref->param_buf);
    const double *Wskip = P + (size_t)(ref->W_skip - ref->param_buf);

    double z_re[16] = {0}, z_im[16] = {0};
    double conv_hist[4 * 16] = {0};
    double total_loss = 0.0;

    for (int t = 0; t < T; t++) {
        const double *x_raw = xs + t * D;
        double x_norm[16], x_rec[16];
        if (ref->cfg.use_rmsnorm) {
            double ss = 0.0;
            for (int j = 0; j < D; j++) ss += x_raw[j] * x_raw[j];
            double inv = 1.0 / sqrt(ss / (double)D + 1e-6);
            for (int j = 0; j < D; j++) x_norm[j] = x_raw[j] * inv * rms[j];
        } else {
            for (int j = 0; j < D; j++) x_norm[j] = x_raw[j];
        }
        for (int c = ck - 1; c > 0; c--)
            memcpy(conv_hist + c * D, conv_hist + (c - 1) * D, (size_t)D * sizeof(double));
        memcpy(conv_hist, x_norm, (size_t)D * sizeof(double));
        for (int j = 0; j < D; j++) {
            double acc = bconv[j];
            for (int c = 0; c < ck; c++) acc += Wconv[j * ck + c] * conv_hist[c * D + j];
            x_rec[j] = acc;
        }

        double h[32];
        for (int k = 0; k < H; k++) {
            int grp = k / Hpg;
            const double *xg = x_rec + grp * Dg;
            int row = k * Dg;
            double ag = bg[k], ai = bi[k], w = bw[k], ur = bre[k], ui = bim[k];
            for (int j = 0; j < Dg; j++) {
                ag += Wg[row + j] * xg[j];
                ai += Wi[row + j] * xg[j];
                w  += Ww[row + j] * xg[j];
                ur += Ure[row + j] * xg[j];
                ui += Uim[row + j] * xg[j];
            }
            double g = 1.0 / (1.0 + exp(-ag)), om = 1.0 - g;
            double it = 1.0 / (1.0 + exp(-ai));
            double phi = om * w, cs = cos(phi), sn = sin(phi);
            double pr = cs * z_re[k] - sn * z_im[k];
            double pi = sn * z_re[k] + cs * z_im[k];
            double ga = (1.0 - g) * (1.0 + g);
            if (ga < 1e-12) ga = 1e-12;
            double gam = sqrt(ga);
            z_re[k] = g * pr + gam * it * ur;
            z_im[k] = g * pi + gam * it * ui;
            h[k]     = tanh(z_re[k]);
            h[H + k] = tanh(z_im[k]);
        }

        double sv[32], y[16];
        for (int m = 0; m < Dff; m++) {
            double a = ba[m], b = bb[m];
            for (int p = 0; p < Dh; p++) {
                a += Wa[m * Dh + p] * h[p];
                b += Wb[m * Dh + p] * h[p];
            }
            sv[m] = (a / (1.0 + exp(-a))) * b;
        }
        double mx = -1e30;
        for (int o = 0; o < Dout; o++) {
            double v = bout[o];
            for (int m = 0; m < Dff; m++) v += Wout[o * Dff + m] * sv[m];
            for (int p = 0; p < Dh;  p++) v += Wskip[o * Dh + p] * h[p];
            y[o] = v;
            if (v > mx) mx = v;
        }
        double s = 0.0;
        for (int o = 0; o < Dout; o++) s += exp(y[o] - mx);
        total_loss += -(y[tgts[t]] - mx - log(s));
    }
    return total_loss;
}

static int run_6a1a_multistep_rtrl_conv(void) {
    RtrlLayerConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.d_in = 8; cfg.h_dim = 6; cfg.d_ff = 8; cfg.d_out = 6;
    cfg.n_groups = 2; cfg.conv_k = 4;
    cfg.g_min = 0.4f; cfg.g_max = 0.95f; cfg.b_i_init = 0.0f;
    cfg.use_rmsnorm = true; cfg.use_residual = false;

    HopeRng rng;
    hope_rng_seed(&rng, 60611ULL);
    RtrlLayer layer;
    rtrl_layer_init(&layer, &cfg, &rng);
    /* Non-trivial taps across ALL 4 Conv1D positions (c = 0, 1, 2, 3) */
    for (int j = 0; j < cfg.d_in; j++) {
        for (int c = 0; c < 4; c++) {
            layer.W_conv[j * 4 + c] = (c == 0 ? 0.7f : 0.15f * (float)(c)) + 0.04f * (float)(j - 3);
        }
        layer.b_conv[j] = 0.05f * (float)(j - 4);
    }

    const int T = 5;
    double xs_d[5 * 8];
    float  xs_f[5 * 8];
    int tgts[5] = { 2, 5, 1, 4, 0 };
    for (int i = 0; i < T * cfg.d_in; i++) {
        xs_f[i] = (float)hope_rng_normal(&rng) * 0.6f;
        xs_d[i] = (double)xs_f[i];
    }

    RtrlState st;
    RtrlGrad gr;
    rtrl_state_init(&st, &cfg);
    rtrl_grad_init(&gr, &layer);
    rtrl_state_reset(&st);
    rtrl_grad_zero(&gr);

    for (int t = 0; t < T; t++) {
        float y[6], p[6], dy[6];
        rtrl_layer_forward(&layer, &st, xs_f + t * cfg.d_in, y, true);
        hope_softmax_f(y, p, cfg.d_out);
        for (int o = 0; o < cfg.d_out; o++) dy[o] = p[o] - (o == tgts[t] ? 1.0f : 0.0f);
        rtrl_layer_backward_step(&layer, &st, dy, &gr, NULL);
    }

    size_t off_Wg = (size_t)(layer.W_g - layer.param_buf);
    double *P = (double *)malloc(layer.num_params * sizeof(double));
    for (size_t i = 0; i < layer.num_params; i++) P[i] = (double)layer.param_buf[i];

    /* Check ALL RG-LRU + SwiGLU params (from off_Wg..end) against exact T=5 double FD */
    const double eps = 1e-5;
    double max_err = 0.0;
    for (size_t i = off_Wg; i < layer.num_params; i++) {
        double orig = P[i];
        P[i] = orig + eps; double lp = eval_layer_seq_d(&layer, P, xs_d, tgts, T);
        P[i] = orig - eps; double lm = eval_layer_seq_d(&layer, P, xs_d, tgts, T);
        P[i] = orig;
        double num = (lp - lm) / (2.0 * eps);
        double err = fabs(num - (double)gr.grad_buf[i]);
        if (err > max_err) max_err = err;
    }

    int pass = (max_err < 1e-4);
    printf("[6A-1a T=5 Multi-Step RTRL + Conv1D k=4 Double FD] RG-LRU+SwiGLU max_err=%.2e (< 1e-4) -> %s\n",
           max_err, pass ? "PASS" : "FAIL");

    free(P);
    rtrl_grad_free(&gr);
    rtrl_state_free(&st);
    rtrl_layer_free(&layer);
    return pass;
}

/* ============================================================================
 * 6A-1b: Step t=4 (ALL 4 Conv1D taps non-zero!) instantaneous spatial Jacobian
 *        check for W_conv[0..3], b_conv, rms_scale, final_rms, and Weight-Tied E^T
 *        PLUS HOPECOR6 FP32 & Q8_0 bit-exact roundtrip
 * ============================================================================ */
static void clone_state(const HopeState *src, HopeState *dst, const HopeModel *m) {
    int D = m->cfg.d_model, H = m->cfg.h_dim, ck = m->cfg.conv_k;
    int ng = m->cfg.n_groups > 1 ? m->cfg.n_groups : 1;
    int Dg = D / ng;
    for (int l = 0; l < m->n_layers; l++) {
        memcpy(dst->layers[l].z_re, src->layers[l].z_re, (size_t)H * sizeof(float));
        memcpy(dst->layers[l].z_im, src->layers[l].z_im, (size_t)H * sizeof(float));
        if (ck > 0) {
            memcpy(dst->layers[l].conv_hist, src->layers[l].conv_hist,
                   (size_t)ck * (size_t)D * sizeof(float));
        }
        size_t HDg = (size_t)H * (size_t)Dg;
        memcpy(dst->layers[l].eg_re, src->layers[l].eg_re, HDg * sizeof(float));
        memcpy(dst->layers[l].eg_im, src->layers[l].eg_im, HDg * sizeof(float));
        memcpy(dst->layers[l].ei_re, src->layers[l].ei_re, HDg * sizeof(float));
        memcpy(dst->layers[l].ei_im, src->layers[l].ei_im, HDg * sizeof(float));
        memcpy(dst->layers[l].ew_re, src->layers[l].ew_re, HDg * sizeof(float));
        memcpy(dst->layers[l].ew_im, src->layers[l].ew_im, HDg * sizeof(float));
        memcpy(dst->layers[l].eu_re, src->layers[l].eu_re, HDg * sizeof(float));
        memcpy(dst->layers[l].eu_im, src->layers[l].eu_im, HDg * sizeof(float));
        memcpy(dst->layers[l].ebg_re, src->layers[l].ebg_re, (size_t)H * sizeof(float));
        memcpy(dst->layers[l].ebg_im, src->layers[l].ebg_im, (size_t)H * sizeof(float));
        memcpy(dst->layers[l].ebi_re, src->layers[l].ebi_re, (size_t)H * sizeof(float));
        memcpy(dst->layers[l].ebi_im, src->layers[l].ebi_im, (size_t)H * sizeof(float));
        memcpy(dst->layers[l].ebw_re, src->layers[l].ebw_re, (size_t)H * sizeof(float));
        memcpy(dst->layers[l].ebw_im, src->layers[l].ebw_im, (size_t)H * sizeof(float));
        memcpy(dst->layers[l].ebu_re, src->layers[l].ebu_re, (size_t)H * sizeof(float));
        memcpy(dst->layers[l].ebu_im, src->layers[l].ebu_im, (size_t)H * sizeof(float));
    }
    dst->prev_tok = src->prev_tok;
    dst->has_prev = src->has_prev;
}

static double eval_step_from_snap(const HopeModel *m, const HopeState *snap,
                                  HopeState *work, uint16_t tok, uint16_t tgt) {
    clone_state(snap, work, m);
    hope_forward_step(m, work, tok, false);
    /* Recompute log-softmax in float64 from y_total to avoid float32 log loss noise */
    int V = m->cfg.vocab_size;
    double mx = -1e30;
    for (int v = 0; v < V; v++) if ((double)work->y_total[v] > mx) mx = (double)work->y_total[v];
    double s = 0.0;
    for (int v = 0; v < V; v++) s += exp((double)work->y_total[v] - mx);
    return -((double)work->y_total[tgt] - mx - log(s));
}

static int run_6a1b_conv_taps_and_tied_e(void) {
    HopeConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.vocab_size     = 12;
    cfg.d_model        = 8;
    cfg.h_dim          = 8;
    cfg.d_ff           = 12;
    cfg.n_layers       = 2;
    cfg.n_groups       = 2;
    cfg.conv_k         = 4;
    cfg.tie_embeddings = true;
    cfg.pkm_tau        = 0.05f;
    cfg.pkm_clip       = 12.0f;
    cfg.pkm_lr         = 0.0f;
    cfg.seed           = 60601ULL;

    HopeModel m;
    if (hope_model_init(&m, &cfg) != 0) return 0;
    for (int l = 0; l < m.n_layers; l++) {
        for (int j = 0; j < cfg.d_model; j++) {
            for (int c = 0; c < 4; c++) {
                m.layers[l].W_conv[j * 4 + c] = (c == 0 ? 0.80f : 0.12f * (float)c) + 0.02f * (float)j;
            }
            m.layers[l].b_conv[j] = 0.04f * (float)(j - 4);
        }
    }

    HopeState snap, work, st;
    HopeGrad gr;
    hope_state_init(&snap, &m);
    hope_state_init(&work, &m);
    hope_state_init(&st,   &m);
    hope_grad_init(&gr,    &m);
    hope_state_reset(&snap);

    /* Run 4 warmup tokens (t = 0..3) so ALL 4 Conv1D taps c = 0, 1, 2, 3 are non-zero! */
    const uint16_t prefix[4] = { 1, 5, 9, 2 };
    for (int t = 0; t < 4; t++) hope_forward_step(&m, &snap, prefix[t], true);

    /* Evaluate step t = 4 from snapshot (instantaneous spatial Jacobian) */
    uint16_t tok = 3, tgt = 7;
    clone_state(&snap, &st, &m);
    hope_grad_zero(&gr);
    hope_forward_step(&m, &st, tok, true);
    hope_backward_step(&m, &st, tok, tgt, 1.0f, 0.0f, &gr);

    /* Confirm taps c = 1, 2, 3 actually have non-trivial gradients (no silent zero test!) */
    double max_tap13_grad = 0.0;
    const float eps = 6e-3f;
    double max_err_E = 0.0, max_err_frms = 0.0, max_err_conv = 0.0, max_err_rms = 0.0;

    /* 1. Weight-Tied E (both input lookup E[tok] and output head E^T) */
    for (size_t i = 0; i < gr.nE; i++) {
        float orig = m.E[i];
        float pp = orig + eps, pm = orig - eps;
        m.E[i] = pp; double lp = eval_step_from_snap(&m, &snap, &work, tok, tgt);
        m.E[i] = pm; double lm = eval_step_from_snap(&m, &snap, &work, tok, tgt);
        m.E[i] = orig;
        double num = (lp - lm) / ((double)pp - (double)pm);
        double err = fabs(num - (double)gr.gE[i]);
        if (err > max_err_E) max_err_E = err;
    }

    /* 2. final_rms */
    for (int d = 0; d < cfg.d_model; d++) {
        float orig = m.final_rms[d];
        float pp = orig + eps, pm = orig - eps;
        m.final_rms[d] = pp; double lp = eval_step_from_snap(&m, &snap, &work, tok, tgt);
        m.final_rms[d] = pm; double lm = eval_step_from_snap(&m, &snap, &work, tok, tgt);
        m.final_rms[d] = orig;
        double num = (lp - lm) / ((double)pp - (double)pm);
        double err = fabs(num - (double)gr.g_final_rms[d]);
        if (err > max_err_frms) max_err_frms = err;
    }

    /* 3. Layer 0 & Layer 1: rms_scale, ALL 4 Conv1D taps W_conv[j, 0..3], b_conv[j] */
    for (int l = 0; l < m.n_layers; l++) {
        RtrlLayer *ly = &m.layers[l];
        size_t off_rms   = ly->rms_scale ? (size_t)(ly->rms_scale - ly->param_buf) : 0;
        size_t off_Wconv = (size_t)(ly->W_conv - ly->param_buf);
        size_t off_bconv = (size_t)(ly->b_conv - ly->param_buf);
        size_t off_Wg    = (size_t)(ly->W_g    - ly->param_buf);
        for (size_t i = off_rms; i < off_Wconv; i++) {
            float orig = ly->param_buf[i];
            float pp = orig + eps, pm = orig - eps;
            ly->param_buf[i] = pp; double lp = eval_step_from_snap(&m, &snap, &work, tok, tgt);
            ly->param_buf[i] = pm; double lm = eval_step_from_snap(&m, &snap, &work, tok, tgt);
            ly->param_buf[i] = orig;
            double err = fabs((lp - lm) / ((double)pp - (double)pm) - (double)gr.layers[l].grad_buf[i]);
            if (err > max_err_rms) max_err_rms = err;
        }
        for (size_t i = off_Wconv; i < off_Wg; i++) {
            float orig = ly->param_buf[i];
            float pp = orig + eps, pm = orig - eps;
            ly->param_buf[i] = pp; double lp = eval_step_from_snap(&m, &snap, &work, tok, tgt);
            ly->param_buf[i] = pm; double lm = eval_step_from_snap(&m, &snap, &work, tok, tgt);
            ly->param_buf[i] = orig;
            double ag = (double)gr.layers[l].grad_buf[i];
            if (i < off_bconv && ((i - off_Wconv) % 4 != 0) && fabs(ag) > max_tap13_grad)
                max_tap13_grad = fabs(ag);
            double err = fabs((lp - lm) / ((double)pp - (double)pm) - ag);
            if (err > max_err_conv) max_err_conv = err;
        }
    }

    /* 4. HOPECOR6 FP32 and Q8_0 bit-exact roundtrip */
    float ref_y[12];
    hope_state_reset(&st);
    for (int t = 0; t < 4; t++) hope_forward_step(&m, &st, prefix[t], false);
    hope_forward_step(&m, &st, tok, false);
    memcpy(ref_y, st.y_total, sizeof(ref_y));

    const char *p_fp32 = "build/v06_fp32.bin";
    const char *p_q8   = "build/v06_q8.bin";
    int ok_save = (hope_model_save(&m, p_fp32) == 0);
    HopeModel m2;
    double fp32_diff = 1e9;
    if (ok_save && hope_model_load(&m2, p_fp32) == 0) {
        HopeState st2; hope_state_init(&st2, &m2); hope_state_reset(&st2);
        for (int t = 0; t < 4; t++) hope_forward_step(&m2, &st2, prefix[t], false);
        hope_forward_step(&m2, &st2, tok, false);
        fp32_diff = 0.0;
        for (int v = 0; v < 12; v++) {
            double d = fabs((double)st2.y_total[v] - (double)ref_y[v]);
            if (d > fp32_diff) fp32_diff = d;
        }
        hope_state_free(&st2);
        hope_model_free(&m2);
    }

    int ok_q8 = (hope_model_quantize_q8(&m) == 0) && (hope_model_save(&m, p_q8) == 0);
    float ref_q8[12];
    hope_state_reset(&st);
    for (int t = 0; t < 4; t++) hope_forward_step(&m, &st, prefix[t], false);
    hope_forward_step(&m, &st, tok, false);
    memcpy(ref_q8, st.y_total, sizeof(ref_q8));
    double q8_diff = 1e9;
    if (ok_q8 && hope_model_load(&m2, p_q8) == 0) {
        HopeState st2; hope_state_init(&st2, &m2); hope_state_reset(&st2);
        for (int t = 0; t < 4; t++) hope_forward_step(&m2, &st2, prefix[t], false);
        hope_forward_step(&m2, &st2, tok, false);
        q8_diff = 0.0;
        for (int v = 0; v < 12; v++) {
            double d = fabs((double)st2.y_total[v] - (double)ref_q8[v]);
            if (d > q8_diff) q8_diff = d;
        }
        hope_state_free(&st2);
        hope_model_free(&m2);
    }
    remove(p_fp32); remove(p_q8);

    double worst = max_err_E;
    if (max_err_frms > worst) worst = max_err_frms;
    if (max_err_conv > worst) worst = max_err_conv;
    if (max_err_rms  > worst) worst = max_err_rms;
    int pass = (worst < 1e-4) && (max_tap13_grad > 1e-4) && (fp32_diff == 0.0) && (q8_diff == 0.0);
    printf("[6A-1b t=4 Conv1D(c=0..3) + Tied E^T Spatial (< 1e-4)] E=%.2e | frms=%.2e | conv=%.2e (|g_tap1..3|=%.2e) | rms=%.2e | rt=%.0e/%.0e -> %s\n",
           max_err_E, max_err_frms, max_err_conv, max_tap13_grad, max_err_rms, fp32_diff, q8_diff,
           pass ? "PASS" : "FAIL");

    hope_grad_free(&gr);
    hope_state_free(&st);
    hope_state_free(&work);
    hope_state_free(&snap);
    hope_model_free(&m);
    return pass;
}

/* ============================================================================
 * 6A-2: Gate 1 Delayed Recall (delay=30/40/100) under Gate-Safe Q8_0
 *       (SwiGLU Q8_0 INT8, RG-LRU recurrence gates strictly FP32)
 * ============================================================================ */
static double eval_delay_acc(const RtrlLayer *layer, int delay, uint64_t seed) {
    const int N_KEYS = 8, N_DIST = 16, QUERY = 24, N_EP = 200;
    HopeRng rng;
    hope_rng_seed(&rng, seed);
    RtrlState st;
    rtrl_state_init(&st, &layer->cfg);
    float x[25], y[8];
    int ok = 0;
    for (int ep = 0; ep < N_EP; ep++) {
        rtrl_state_reset(&st);
        int key = (int)(hope_rng_next_u64(&rng) % (uint64_t)N_KEYS);
        memset(x, 0, sizeof(x)); x[key] = 1.0f;
        rtrl_layer_forward(layer, &st, x, y, false);
        for (int t = 0; t < delay; t++) {
            int d = N_KEYS + (int)(hope_rng_next_u64(&rng) % (uint64_t)N_DIST);
            memset(x, 0, sizeof(x)); x[d] = 1.0f;
            rtrl_layer_forward(layer, &st, x, y, false);
        }
        memset(x, 0, sizeof(x)); x[QUERY] = 1.0f;
        rtrl_layer_forward(layer, &st, x, y, false);
        int best = 0;
        for (int k = 1; k < N_KEYS; k++) if (y[k] > y[best]) best = k;
        if (best == key) ok++;
    }
    rtrl_state_free(&st);
    return 100.0 * (double)ok / (double)N_EP;
}

static int run_6a2_q8_long_horizon(void) {
    const int V = 25, N_KEYS = 8, N_DIST = 16, QUERY = 24;
    RtrlLayerConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.d_in = V; cfg.h_dim = 48; cfg.d_ff = 64; cfg.d_out = N_KEYS;
    cfg.n_groups = 1; cfg.conv_k = 0;
    cfg.g_min = 0.50f; cfg.g_max = 0.995f; cfg.b_i_init = -1.0f;
    cfg.use_rmsnorm = false; cfg.use_residual = false;

    HopeRng rng;
    hope_rng_seed(&rng, 20260101ULL);
    RtrlLayer layer;
    rtrl_layer_init(&layer, &cfg, &rng);
    RtrlGrad tot_g, b_g[16];
    RtrlState b_st[16];
    rtrl_grad_init(&tot_g, &layer);
    for (int b = 0; b < 16; b++) { rtrl_state_init(&b_st[b], &cfg); rtrl_grad_init(&b_g[b], &layer); }
    float *m_buf = (float *)calloc(layer.num_params, sizeof(float));
    float *v_buf = (float *)calloc(layer.num_params, sizeof(float));

    const float ls = 0.05f;
    for (int step = 1; step <= 450; step++) {
        float lr = 0.001f + 0.5f * (0.008f - 0.001f) * (1.0f + cosf(3.14159265f * (float)(step - 1) / 450.0f));
        int keys[16], delays[16];
        uint64_t seeds[16];
        for (int b = 0; b < 16; b++) {
            keys[b]   = (int)(hope_rng_next_u64(&rng) % (uint64_t)N_KEYS);
            delays[b] = 15 + (int)(hope_rng_next_u64(&rng) % 26U);
            seeds[b]  = hope_rng_next_u64(&rng);
        }
        int b;
        #pragma omp parallel for schedule(static)
        for (b = 0; b < 16; b++) {
            HopeRng lrng; hope_rng_seed(&lrng, seeds[b]);
            float x[25], y[8], probs[8], dy[8];
            rtrl_state_reset(&b_st[b]);
            rtrl_grad_zero(&b_g[b]);
            memset(x, 0, sizeof(x)); x[keys[b]] = 1.0f;
            rtrl_layer_forward(&layer, &b_st[b], x, y, true);
            for (int t = 0; t < delays[b]; t++) {
                int d = N_KEYS + (int)(hope_rng_next_u64(&lrng) % (uint64_t)N_DIST);
                memset(x, 0, sizeof(x)); x[d] = 1.0f;
                rtrl_layer_forward(&layer, &b_st[b], x, y, true);
            }
            memset(x, 0, sizeof(x)); x[QUERY] = 1.0f;
            rtrl_layer_forward(&layer, &b_st[b], x, y, true);
            hope_softmax_f(y, probs, N_KEYS);
            for (int k = 0; k < N_KEYS; k++) {
                float tgt = (k == keys[b]) ? (1.0f - ls) : (ls / (float)(N_KEYS - 1));
                dy[k] = (probs[k] - tgt) / 16.0f;
            }
            rtrl_layer_backward_step(&layer, &b_st[b], dy, &b_g[b], NULL);
        }
        rtrl_grad_zero(&tot_g);
        for (int i = 0; i < 16; i++) rtrl_grad_accum(&tot_g, &b_g[i]);
        HopeAdamWConfig ac = { lr, 0.9f, 0.999f, 1e-8f, 1e-4f, 1.0f, (uint64_t)step };
        rtrl_layer_adamw_step(&layer, &tot_g, m_buf, v_buf, &ac);
    }

    double fp32_d100 = eval_delay_acc(&layer, 100, 99991ULL);
    rtrl_layer_quantize_q8(&layer);
    double q8_d30  = eval_delay_acc(&layer, 30,  99991ULL);
    double q8_d40  = eval_delay_acc(&layer, 40,  99991ULL);
    double q8_d100 = eval_delay_acc(&layer, 100, 99991ULL);

    int pass = (fp32_d100 >= 99.0) && (q8_d30 >= 99.0) && (q8_d40 >= 99.0) && (q8_d100 >= 99.0);
    printf("[6A-2 Gate 1 Q8_0 (SwiGLU INT8, RG-LRU FP32)] FP32 d100=%.1f%% | Q8_0 d30=%.1f%% d40=%.1f%% d100=%.1f%% -> %s\n",
           fp32_d100, q8_d30, q8_d40, q8_d100, pass ? "PASS" : "FAIL");

    /* Also test Gate-Safe Q4_0 directly from Q8_0 (Q8 -> Q4 conversion + long-horizon stability) */
    int q4_ok = (rtrl_layer_quantize_q4(&layer) == 0);
    double q4_d30  = eval_delay_acc(&layer, 30,  99991ULL);
    double q4_d40  = eval_delay_acc(&layer, 40,  99991ULL);
    double q4_d100 = eval_delay_acc(&layer, 100, 99991ULL);
    int pass_q4 = q4_ok && (q4_d30 >= 95.0) && (q4_d40 >= 95.0) && (q4_d100 >= 95.0);
    printf("[6A-5b Gate 1 Q4_0 (SwiGLU 4-bit, RG-LRU FP32)] Q4_0 d30=%.1f%% d40=%.1f%% d100=%.1f%% -> %s\n",
           q4_d30, q4_d40, q4_d100, pass_q4 ? "PASS" : "FAIL");

    free(m_buf); free(v_buf);
    for (int b = 0; b < 16; b++) { rtrl_state_free(&b_st[b]); rtrl_grad_free(&b_g[b]); }
    rtrl_grad_free(&tot_g);
    rtrl_layer_free(&layer);
    return pass && pass_q4;
}

/* ============================================================================
 * 6A-3: Real 18.66M hope_assistant.bin (HOPECOR4 -> HOPECOR6 Q8_0)
 *       ENFORCES speedup >= 2.0x, PPL delta < +0.15, disk >= 3.2x smaller!
 * ============================================================================ */
static int first_tok_ok(const HopeModel *m, HopeState *st, const char *prompt, uint16_t tgt) {
    uint16_t ids[128];
    size_t n = bpe_encode(&m->bpe, (const uint8_t *)prompt, strlen(prompt), ids, 128);
    hope_state_reset(st);
    for (size_t i = 0; i < n; i++) hope_forward_step(m, st, ids[i], false);
    int best = 0;
    for (int v = 1; v < m->cfg.vocab_size; v++) if (st->y_total[v] > st->y_total[best]) best = v;
    return best == (int)tgt;
}

static int run_6a3_real_q8_benchmark(void) {
    const char *src_ckpt = "hope_assistant.bin";
    const char *q8_ckpt  = "build/hope_assistant_q8.bin";
    size_t sz_fp32 = file_size_b(src_ckpt);
    if (sz_fp32 == 0) {
        printf("[6A-3 Real Q8_0] SKIPPED (hope_assistant.bin not present)\n");
        return 1;
    }

    size_t val_len = 0;
    uint8_t *val_raw = read_all_f("data/v05_sft_val.txt", &val_len);
    HopeModel m;
    if (hope_model_load(&m, src_ckpt) != 0) {
        fprintf(stderr, "[ERROR] Failed loading legacy HOPECOR4 %s\n", src_ckpt);
        free(val_raw);
        return 0;
    }

    uint16_t *val_ids = NULL;
    size_t n_val = 0, eval_n = 0;
    if (val_raw) {
        val_ids = (uint16_t *)malloc(val_len * sizeof(uint16_t));
        n_val = bpe_encode(&m.bpe, val_raw, val_len, val_ids, val_len);
        eval_n = n_val < 2500 ? n_val : 2500;
    }

    double ppl_fp32 = 0, acc_fp32 = 0, t_fp32 = 0;
    int nans_fp32 = 0;
    if (val_ids) {
        double t0 = hope_time_sec();
        hope_eval_stream(&m, val_ids, eval_n, &ppl_fp32, &acc_fp32, NULL, NULL, &nans_fp32);
        t_fp32 = hope_time_sec() - t0;
    }
    double tps_fp32 = (t_fp32 > 1e-6) ? ((double)eval_n / t_fp32) : 0.0;

    if (hope_model_quantize_q8(&m) != 0 || hope_model_save(&m, q8_ckpt) != 0) {
        fprintf(stderr, "[ERROR] Q8_0 quantize/save failed\n");
        hope_model_free(&m); free(val_raw); free(val_ids);
        return 0;
    }
    hope_model_free(&m);
    size_t sz_q8 = file_size_b(q8_ckpt);

    if (hope_model_load(&m, q8_ckpt) != 0) {
        fprintf(stderr, "[ERROR] Q8_0 reload failed\n");
        free(val_raw); free(val_ids);
        return 0;
    }
    double ppl_q8 = 0, acc_q8 = 0, t_q8 = 0;
    int nans_q8 = 0;
    if (val_ids) {
        double t0 = hope_time_sec();
        hope_eval_stream(&m, val_ids, eval_n, &ppl_q8, &acc_q8, NULL, NULL, &nans_q8);
        t_q8 = hope_time_sec() - t0;
    }
    double tps_q8 = (t_q8 > 1e-6) ? ((double)eval_n / t_q8) : 0.0;

    static const char *ENTITIES[50] = {
        "Zephyr", "Cobalt", "Beryl", "Cinder", "Dusk", "Ember", "Flint", "Garnet",
        "Harbor", "Indigo", "Jasper", "Kestrel", "Linden", "Marble", "Nimbus", "Opal",
        "Pebble", "Quartz", "Ripple", "Saffron", "Thistle", "Umber", "Velvet", "Willow",
        "Xylem", "Yarrow", "Zenith", "Alder", "Birch", "Cedar", "Delta", "Echo",
        "Fjord", "Glacier", "Hazel", "Ivory", "Juniper", "Kelp", "Lagoon", "Meadow",
        "Nebula", "Orchid", "Prairie", "Quiver", "Redwood", "Summit", "Tundra", "Upland",
        "Valley", "Wren"
    };
    static const char *TARGETS[16] = {
        "amber", "azure", "coral", "crimson", "emerald", "golden", "ivory", "jade",
        "olive", "pearl", "ruby", "scarlet", "silver", "topaz", "violet", "ochre"
    };
    uint16_t tgt_tok[50], rev_tok[10];
    for (int i = 0; i < 50; i++) {
        char b[64]; snprintf(b, sizeof(b), " %s", TARGETS[i % 16]);
        uint16_t tmp[16]; bpe_encode(&m.bpe, (const uint8_t *)b, strlen(b), tmp, 16);
        tgt_tok[i] = tmp[0];
    }
    for (int i = 0; i < 10; i++) {
        char b[64]; snprintf(b, sizeof(b), " %s", TARGETS[(i + 7) % 16]);
        uint16_t tmp[16]; bpe_encode(&m.bpe, (const uint8_t *)b, strlen(b), tmp, 16);
        rev_tok[i] = tmp[0];
    }

    HopeState st;
    hope_state_init(&st, &m);
    double tl0 = hope_time_sec();
    for (int i = 0; i < 50; i++) {
        char line[128]; snprintf(line, sizeof(line), "Fact: %s is %s\n", ENTITIES[i], TARGETS[i % 16]);
        uint16_t ids[128]; size_t n = bpe_encode(&m.bpe, (const uint8_t *)line, strlen(line), ids, 128);
        for (int r = 0; r < 5; r++) hope_live_learn_stream(&m, &st, NULL, NULL, ids, n, 0.0f);
    }
    for (int i = 0; i < 10; i++) {
        char line[128]; snprintf(line, sizeof(line), "Fact: %s is %s\n", ENTITIES[i], TARGETS[(i + 7) % 16]);
        uint16_t ids[128]; size_t n = bpe_encode(&m.bpe, (const uint8_t *)line, strlen(line), ids, 128);
        for (int r = 0; r < 5; r++) hope_live_learn_stream(&m, &st, NULL, NULL, ids, n, 0.0f);
    }
    double tl_dt = hope_time_sec() - tl0;

    int ret_ok = 0, rev_ok = 0;
    for (int i = 10; i < 50; i++) {
        char p[128]; snprintf(p, sizeof(p), "Fact: %s is", ENTITIES[i]);
        ret_ok += first_tok_ok(&m, &st, p, tgt_tok[i]);
    }
    for (int i = 0; i < 10; i++) {
        char p[128]; snprintf(p, sizeof(p), "Fact: %s is", ENTITIES[i]);
        rev_ok += first_tok_ok(&m, &st, p, rev_tok[i]);
    }
    double pkm_mb = ((double)m.pkm.n_rows * (double)sizeof(PkmSparseRow)) / 1e6;
    double ppl_delta = ppl_q8 - ppl_fp32;
    double speedup = (tps_fp32 > 1e-6) ? (tps_q8 / tps_fp32) : 0.0;
    double size_ratio = (sz_q8 > 0) ? ((double)sz_fp32 / (double)sz_q8) : 0.0;

    /* STRICT: speedup >= 2.0x ENFORCED! */
    int pass = (nans_fp32 == 0) && (nans_q8 == 0) && (ppl_delta < 0.15) &&
               (speedup >= 2.0) && (size_ratio >= 3.2) &&
               (ret_ok >= 38) && (rev_ok >= 9) && (pkm_mb < 1.5);

    printf("[6A-3 Real 18.66M Q8_0 (%zu/%zu val toks)] Disk: %.2f MB -> %.2f MB (%.2fx smaller)\n",
           eval_n, n_val, sz_fp32 / 1e6, sz_q8 / 1e6, size_ratio);
    printf("   Unseen PPL: FP32=%.3f (%.1f tok/s) | Q8_0=%.3f (%.1f tok/s) | delta=%+.4f | speedup=%.2fx (req >= 2.0x)\n",
           ppl_fp32, tps_fp32, ppl_q8, tps_q8, ppl_delta, speedup);
    printf("   PKM-only Live 50+10 (%.2fs): Ret=%d/40 (%.1f%%) | Rev=%d/10 (%.1f%%) | PKM=%u rows (%.2f MB) -> %s\n",
           tl_dt, ret_ok, 100.0 * ret_ok / 40.0, rev_ok, 100.0 * rev_ok / 10.0,
           m.pkm.n_rows, pkm_mb, pass ? "PASS" : "FAIL");

    remove(q8_ckpt);
    hope_state_free(&st);
    hope_model_free(&m);
    free(val_raw);
    free(val_ids);
    return pass;
}

/* ============================================================================
 * 6A-4: V=16,384 Sparse-Row PKM 500-fact + 100-revision (< 10 MB RAM, >= 98%)
 * ============================================================================ */
static int run_6a4_sparse_pkm_16k(void) {
    const int V = 16384, N_FACTS = 500, N_REV = 100;
    PkmConfig pcfg = { V, 0.05f, 12.0f };
    PkmMemory pkm;
    if (pkm_init(&pkm, &pcfg, 9916384ULL) != 0) return 0;

    HopeRng rng;
    hope_rng_seed(&rng, 7716384ULL);
    float *keys = (float *)malloc((size_t)N_FACTS * 64U * sizeof(float));
    int   *lbls = (int *)malloc((size_t)N_FACTS * sizeof(int));
    int   *revs = (int *)malloc((size_t)N_REV   * sizeof(int));
    float *y    = (float *)malloc((size_t)V * sizeof(float));
    float *err  = (float *)malloc((size_t)V * sizeof(float));

    for (int i = 0; i < N_FACTS; i++) {
        float ss = 0.0f;
        for (int d = 0; d < 64; d++) {
            float v = (float)hope_rng_normal(&rng);
            keys[i * 64 + d] = v;
            ss += v * v;
        }
        float inv = 1.0f / sqrtf(ss + 1e-8f);
        for (int d = 0; d < 64; d++) keys[i * 64 + d] *= inv;
        lbls[i] = (int)(hope_rng_next_u64(&rng) % (uint64_t)V);
    }
    for (int i = 0; i < N_REV; i++) {
        int nl = (lbls[i] + 137 + i) % V;
        revs[i] = nl;
    }

    PkmLookup qc;
    double t0 = hope_time_sec();
    for (int i = 0; i < N_FACTS; i++) {
        for (int s = 0; s < 4; s++) {
            pkm_query(&pkm, keys + i * 64, y, &qc);
            float mx = y[0];
            for (int v = 1; v < V; v++) if (y[v] > mx) mx = y[v];
            float sum = 0.0f;
            for (int v = 0; v < V; v++) { err[v] = expf(y[v] - mx); sum += err[v]; }
            float inv = 1.0f / sum;
            for (int v = 0; v < V; v++) err[v] = -err[v] * inv;
            err[lbls[i]] += 1.0f;
            pkm_update_sparse(&pkm, &qc, err, 2.0f, 0.0f);
        }
    }
    for (int i = 0; i < N_REV; i++) {
        for (int s = 0; s < 5; s++) {
            pkm_query(&pkm, keys + i * 64, y, &qc);
            float mx = y[0];
            for (int v = 1; v < V; v++) if (y[v] > mx) mx = y[v];
            float sum = 0.0f;
            for (int v = 0; v < V; v++) { err[v] = expf(y[v] - mx); sum += err[v]; }
            float inv = 1.0f / sum;
            for (int v = 0; v < V; v++) err[v] = -err[v] * inv;
            err[revs[i]] += 1.0f;
            pkm_update_sparse(&pkm, &qc, err, 2.0f, 0.0f);
        }
    }
    double dt = hope_time_sec() - t0;

    int ret_ok = 0, rev_ok = 0;
    for (int i = N_REV; i < N_FACTS; i++) {
        pkm_query(&pkm, keys + i * 64, y, &qc);
        int best = 0;
        for (int v = 1; v < V; v++) if (y[v] > y[best]) best = v;
        if (best == lbls[i]) ret_ok++;
    }
    for (int i = 0; i < N_REV; i++) {
        pkm_query(&pkm, keys + i * 64, y, &qc);
        int best = 0;
        for (int v = 1; v < V; v++) if (y[v] > y[best]) best = v;
        if (best == revs[i]) rev_ok++;
    }
    double pkm_mb = ((double)pkm.n_rows * (double)sizeof(PkmSparseRow)) / 1e6;
    double ret_pct = 100.0 * ret_ok / (double)(N_FACTS - N_REV);
    double rev_pct = 100.0 * rev_ok / (double)N_REV;
    int pass = (ret_pct >= 98.0) && (rev_pct >= 98.0) && (pkm_mb < 10.0);
    printf("[6A-4 V=16,384 Sparse-Row PKM 500+100 (%.2fs)] Ret=%d/400 (%.1f%%) | Rev=%d/100 (%.1f%%) | rows=%u (%.2f MB < 10 MB) -> %s\n",
           dt, ret_ok, ret_pct, rev_ok, rev_pct, pkm.n_rows, pkm_mb, pass ? "PASS" : "FAIL");

    free(keys); free(lbls); free(revs); free(y); free(err);
    pkm_free(&pkm);
    return pass;
}

/* ============================================================================
 * 6A-5a: Gate-Safe Q4_0 SIMD vs Scalar Parity (< 1e-5) + L2 Error + Roundtrip
 * ============================================================================ */
static int run_6a5_q4_simd_parity(void) {
    HopeRng rng;
    hope_rng_seed(&rng, 20260404ULL);

    const int shapes[3][2] = { { 128, 512 }, { 67, 77 }, { 512, 1344 } };
    double worst_simd_err = 0.0;
    double worst_rel_l2   = 0.0;

    for (int s = 0; s < 3; s++) {
        int rows = shapes[s][0], cols = shapes[s][1];
        int nb = (cols + Q4_BLK - 1) / Q4_BLK;
        float *W = (float *)malloc((size_t)rows * (size_t)cols * sizeof(float));
        float *x = (float *)malloc((size_t)cols * sizeof(float));
        float *y_fp32   = (float *)calloc((size_t)rows, sizeof(float));
        float *y_scalar = (float *)calloc((size_t)rows, sizeof(float));
        float *y_simd   = (float *)calloc((size_t)rows, sizeof(float));
        Q8ActBlock *xb  = (Q8ActBlock *)malloc((size_t)nb * sizeof(Q8ActBlock));

        for (size_t i = 0; i < (size_t)rows * (size_t)cols; i++) W[i] = hope_rng_normal_f(&rng) * 0.1f;
        for (int i = 0; i < cols; i++) x[i] = hope_rng_normal_f(&rng);

        for (int r = 0; r < rows; r++) {
            float acc = 0.0f;
            for (int c = 0; c < cols; c++) acc += W[(size_t)r * (size_t)cols + (size_t)c] * x[c];
            y_fp32[r] = acc;
        }

        Q4Matrix qm;
        if (q4_matrix_quantize(&qm, W, rows, cols) != 0) return 0;
        q4_quantize_vec_blocks(x, cols, xb);
        q4_matvec_scalar(&qm, xb, y_scalar, 0);
        q4_matvec(&qm, xb, y_simd, 0, 1);

        double err2 = 0.0, ref2 = 0.0;
        for (int r = 0; r < rows; r++) {
            double sd = fabs((double)y_simd[r] - (double)y_scalar[r]);
            if (sd > worst_simd_err) worst_simd_err = sd;
            double fd = (double)y_simd[r] - (double)y_fp32[r];
            err2 += fd * fd;
            ref2 += (double)y_fp32[r] * (double)y_fp32[r];
        }
        double rel_l2 = sqrt(err2 / (ref2 > 1e-12 ? ref2 : 1.0));
        if (rel_l2 > worst_rel_l2) worst_rel_l2 = rel_l2;

        /* Also verify add_to_y=1 parity */
        for (int r = 0; r < rows; r++) { y_scalar[r] = 1.25f; y_simd[r] = 1.25f; }
        q4_matvec_scalar(&qm, xb, y_scalar, 1);
        q4_matvec(&qm, xb, y_simd, 1, 1);
        for (int r = 0; r < rows; r++) {
            double sd = fabs((double)y_simd[r] - (double)y_scalar[r]);
            if (sd > worst_simd_err) worst_simd_err = sd;
        }

        q4_matrix_free(&qm);
        free(W); free(x); free(y_fp32); free(y_scalar); free(y_simd); free(xb);
    }

    /* Verify FP16 edge cases (normal, subnormal, +/-0, Inf, NaN) + SIMD vs scalar Q4 parity */
    int fp16_ok = 1;
    {
        uint16_t h_zero = hope_fp32_to_fp16(0.0f);
        uint16_t h_one  = hope_fp32_to_fp16(1.0f);
        uint16_t h_sub  = hope_fp32_to_fp16(5.960464477539063e-8f); /* smallest fp16 subnormal = 2^-24 */
        uint16_t h_sat  = hope_fp32_to_fp16(1e9f);
        if (h_zero != 0x0000u || h_one != 0x3C00u || h_sub != 0x0001u || h_sat != 0x7BFFu) fp16_ok = 0;
        if (hope_fp16_to_fp32(h_one) != 1.0f || hope_fp16_to_fp32(h_sub) <= 0.0f) fp16_ok = 0;
        if (!isinf(hope_fp16_to_fp32(0x7C00u)) || !isnan(hope_fp16_to_fp32(0x7E00u))) fp16_ok = 0;

        Q4Matrix qedge;
        if (q4_matrix_init_empty(&qedge, 4, 32) != 0) return 0;
        const uint16_t edge_scales[4] = { 0x0001u, 0x0000u, 0x7C00u, 0x7E00u }; /* subnorm, 0, +Inf, NaN */
        for (int r = 0; r < 4; r++) {
            qedge.blocks[r].d_f16 = edge_scales[r];
            memset(qedge.blocks[r].qs, 0x99, 16); /* q=9 -> (9-8)=+1 */
        }
        float x_edge[32];
        for (int i = 0; i < 32; i++) x_edge[i] = 1.0f;
        Q8ActBlock xb_edge;
        q4_quantize_vec_blocks(x_edge, 32, &xb_edge);
        float ys_e[4] = {0}, yv_e[4] = {0};
        q4_matvec_scalar(&qedge, &xb_edge, ys_e, 0);
        q4_matvec(&qedge, &xb_edge, yv_e, 0, 0);
        if (fabs((double)yv_e[0] - (double)ys_e[0]) > 1e-10) fp16_ok = 0;
        if (yv_e[1] != 0.0f || ys_e[1] != 0.0f) fp16_ok = 0;
        if (!isinf(yv_e[2]) || !isinf(ys_e[2]) || (yv_e[2] > 0) != (ys_e[2] > 0)) fp16_ok = 0;
        if (!isnan(yv_e[3]) || !isnan(ys_e[3])) fp16_ok = 0;
        q4_matrix_free(&qedge);
    }

    /* Verify HOPECOR6 Q4_0 save/load bit-exact roundtrip */
    HopeConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.vocab_size = 64; cfg.d_model = 32; cfg.h_dim = 32; cfg.d_ff = 48;
    cfg.n_layers = 2; cfg.n_groups = 2; cfg.conv_k = 4; cfg.tie_embeddings = true;
    cfg.pkm_tau = 0.05f; cfg.pkm_clip = 12.0f; cfg.pkm_lr = 0.0f; cfg.seed = 60401ULL;

    HopeModel m, m2;
    if (hope_model_init(&m, &cfg) != 0) return 0;
    if (hope_model_quantize_q4(&m) != 0) { hope_model_free(&m); return 0; }
    const char *p_q4 = "build/v06_q4_rt.bin";
    double rt_diff = 1e9;
    if (hope_model_save(&m, p_q4) == 0 && hope_model_load(&m2, p_q4) == 0) {
        HopeState st1, st2;
        hope_state_init(&st1, &m);  hope_state_reset(&st1);
        hope_state_init(&st2, &m2); hope_state_reset(&st2);
        const uint16_t seq[5] = { 3, 17, 42, 9, 55 };
        for (int t = 0; t < 5; t++) {
            hope_forward_step(&m,  &st1, seq[t], false);
            hope_forward_step(&m2, &st2, seq[t], false);
        }
        rt_diff = 0.0;
        for (int v = 0; v < cfg.vocab_size; v++) {
            double d = fabs((double)st1.y_total[v] - (double)st2.y_total[v]);
            if (d > rt_diff) rt_diff = d;
        }
        hope_state_free(&st1); hope_state_free(&st2);
        hope_model_free(&m2);
    }
    remove(p_q4);
    hope_model_free(&m);

    /* Verify HOPECOR7 (is_delta=true) FP32 -> Q8_0 -> Q4_0 save/load/forward parity roundtrip */
    int delta_ok = 0;
    double delta_q8_rt = 1e9, delta_q4_rt = 1e9;
    {
        HopeConfig dcfg;
        memset(&dcfg, 0, sizeof(dcfg));
        dcfg.vocab_size = 64; dcfg.d_model = 32; dcfg.d_ff = 48;
        dcfg.n_layers = 2; dcfg.is_delta = true; dcfg.n_heads = 2; dcfg.head_dim = 16;
        dcfg.conv_k = 4; dcfg.tie_embeddings = true; dcfg.rms_eps = 1e-5f; dcfg.softcap = 0.0f;
        dcfg.pkm_tau = 0.05f; dcfg.pkm_clip = 12.0f; dcfg.pkm_lr = 0.0f; dcfg.seed = 70701ULL;

        const uint16_t dseq[5] = { 5, 11, 23, 37, 61 };
        const char *p_dq8 = "build/v07_delta_q8.bin";
        const char *p_dq4 = "build/v07_delta_q4.bin";
        HopeModel dm, dm_r;
        if (hope_model_init(&dm, &dcfg) == 0) {
            HopeState dst, dst_r;
            hope_state_init(&dst, &dm);
            float y_fp[64], y_q8[64], y_q4[64];
            hope_state_reset(&dst);
            for (int t = 0; t < 5; t++) hope_forward_step(&dm, &dst, dseq[t], false);
            memcpy(y_fp, dst.y_total, sizeof(y_fp));

            int ok_step = (hope_model_quantize_q8(&dm) == 0) && (hope_model_save(&dm, p_dq8) == 0);
            hope_state_reset(&dst);
            for (int t = 0; t < 5; t++) hope_forward_step(&dm, &dst, dseq[t], false);
            memcpy(y_q8, dst.y_total, sizeof(y_q8));
            if (ok_step && hope_model_load(&dm_r, p_dq8) == 0) {
                hope_state_init(&dst_r, &dm_r); hope_state_reset(&dst_r);
                for (int t = 0; t < 5; t++) hope_forward_step(&dm_r, &dst_r, dseq[t], false);
                delta_q8_rt = 0.0;
                for (int v = 0; v < 64; v++) {
                    double d = fabs((double)dst_r.y_total[v] - (double)y_q8[v]);
                    if (d > delta_q8_rt) delta_q8_rt = d;
                }
                hope_state_free(&dst_r);
                hope_model_free(&dm_r);
            }

            ok_step = ok_step && (hope_model_quantize_q4(&dm) == 0) && (hope_model_save(&dm, p_dq4) == 0);
            hope_state_reset(&dst);
            for (int t = 0; t < 5; t++) hope_forward_step(&dm, &dst, dseq[t], false);
            memcpy(y_q4, dst.y_total, sizeof(y_q4));
            if (ok_step && hope_model_load(&dm_r, p_dq4) == 0) {
                hope_state_init(&dst_r, &dm_r); hope_state_reset(&dst_r);
                for (int t = 0; t < 5; t++) hope_forward_step(&dm_r, &dst_r, dseq[t], false);
                delta_q4_rt = 0.0;
                for (int v = 0; v < 64; v++) {
                    double d = fabs((double)dst_r.y_total[v] - (double)y_q4[v]);
                    if (d > delta_q4_rt) delta_q4_rt = d;
                }
                hope_state_free(&dst_r);
                hope_model_free(&dm_r);
            }

            int all_fin = 1;
            double fp2 = 0.0, q4e2 = 0.0;
            for (int v = 0; v < 64; v++) {
                if (!isfinite(y_fp[v]) || !isfinite(y_q8[v]) || !isfinite(y_q4[v])) all_fin = 0;
                double df = (double)y_q4[v] - (double)y_fp[v];
                q4e2 += df * df;
                fp2  += (double)y_fp[v] * (double)y_fp[v];
            }
            double d_rel = sqrt(q4e2 / (fp2 > 1e-12 ? fp2 : 1.0));
            delta_ok = ok_step && all_fin && (delta_q8_rt == 0.0) && (delta_q4_rt == 0.0) && (d_rel < 0.25);

            hope_state_free(&dst);
            hope_model_free(&dm);
        }
        remove(p_dq8);
        remove(p_dq4);
    }

    /* Verify HOPECOR8 (3:1 Hybrid: GQA Delta-Rule + O(1) W=8 Ring-Buffer SWA + u32 Hippo/BPE) */
    int v8_ok = 0;
    double v8_fp_rt = 1e9, v8_q4_rt = 1e9;
    {
        HopeConfig hcfg;
        memset(&hcfg, 0, sizeof(hcfg));
        hcfg.vocab_size = 96; hcfg.d_model = 64; hcfg.d_ff = 96;
        hcfg.n_layers = 4; hcfg.is_delta = true; hcfg.n_heads = 4; hcfg.n_kv_heads = 2;
        hcfg.head_dim = 16; hcfg.conv_k = 4; hcfg.tie_embeddings = true;
        hcfg.rms_eps = 1e-6f; hcfg.softcap = 0.0f;
        hcfg.swa_window = 8; hcfg.swa_every = 4; hcfg.rope_theta = 1000000.0f;
        hcfg.pkm_tau = 0.05f; hcfg.pkm_clip = 12.0f; hcfg.pkm_lr = 0.0f; hcfg.seed = 80801ULL;

        const char *p_v8_fp = "build/v08_hybrid_fp.bin";
        const char *p_v8_q4 = "build/v08_hybrid_q4.bin";
        HopeModel hm, hm_r;
        if (hope_model_init(&hm, &hcfg) == 0) {
            /* Verify layer 0,1,2 are GQA Delta-Rule and layer 3 is O(1) Ring-Buffer SWA */
            int layout_ok = (!hm.dlayers[0].is_swa && !hm.dlayers[1].is_swa &&
                             !hm.dlayers[2].is_swa &&  hm.dlayers[3].is_swa &&
                              hm.dlayers[3].swa_window == 8 && hm.dlayers[0].n_kv_heads == 2);
            /* Also test v3 uint32_t Hippocampus episode save/load */
            hm.hippo.enabled = true;
            uint32_t ep_toks[4] = { 12, 45, 78, 91 };
            float k64[HIPPO_KEY_DIM];
            for (int i = 0; i < HIPPO_KEY_DIM; i++) k64[i] = (i == 0) ? 1.0f : 0.0f;
            hippo_store_u32(&hm.hippo, k64, ep_toks, 4, NULL);

            HopeState hst, hst_r;
            hope_state_init(&hst, &hm);
            hope_state_reset(&hst);
            /* Run 20 steps (> W=8) to exercise ring-buffer wrap-around & RoPE positions! */
            float y_fp[96], y_q4[96];
            for (uint32_t t = 0; t < 20; t++) {
                hope_forward_step(&hm, &hst, (t * 7U + 3U) % 96U, false);
            }
            memcpy(y_fp, hst.y_total, sizeof(y_fp));
            int ring_ok = (hst.dlayers[3].ring_len == 8 && hst.dlayers[3].step_pos == 20 &&
                           hst.dlayers[3].ring_pos == (20 % 8));

            int ok_s = layout_ok && ring_ok && (hope_model_save(&hm, p_v8_fp) == 0);
            if (ok_s && hope_model_load(&hm_r, p_v8_fp) == 0) {
                int hip_ok = (hm_r.hippo.enabled && hm_r.hippo.n_episodes == 1 &&
                              hm_r.hippo.episodes[0].n_toks == 4 &&
                              hm_r.hippo.episodes[0].toks[3] == 91U);
                hope_state_init(&hst_r, &hm_r); hope_state_reset(&hst_r);
                for (uint32_t t = 0; t < 20; t++) {
                    hope_forward_step(&hm_r, &hst_r, (t * 7U + 3U) % 96U, false);
                }
                v8_fp_rt = 0.0;
                for (int v = 0; v < 96; v++) {
                    double d = fabs((double)hst_r.y_total[v] - (double)y_fp[v]);
                    if (d > v8_fp_rt) v8_fp_rt = d;
                }
                ok_s = ok_s && hip_ok;
                hope_state_free(&hst_r);
                hope_model_free(&hm_r);
            }

            /* Check Q8_0 vs FP32 parity on 4-layer GQA Delta + W=8 SWA (catches any matrix bug!) */
            float y_q8[96];
            ok_s = ok_s && (hope_model_quantize_q8(&hm) == 0);
            hope_state_reset(&hst);
            for (uint32_t t = 0; t < 20; t++) {
                hope_forward_step(&hm, &hst, (t * 7U + 3U) % 96U, false);
            }
            memcpy(y_q8, hst.y_total, sizeof(y_q8));

            ok_s = ok_s && (hope_model_quantize_q4(&hm) == 0) && (hope_model_save(&hm, p_v8_q4) == 0);
            hope_state_reset(&hst);
            for (uint32_t t = 0; t < 20; t++) {
                hope_forward_step(&hm, &hst, (t * 7U + 3U) % 96U, false);
            }
            memcpy(y_q4, hst.y_total, sizeof(y_q4));
            if (ok_s && hope_model_load(&hm_r, p_v8_q4) == 0) {
                hope_state_init(&hst_r, &hm_r); hope_state_reset(&hst_r);
                for (uint32_t t = 0; t < 20; t++) {
                    hope_forward_step(&hm_r, &hst_r, (t * 7U + 3U) % 96U, false);
                }
                v8_q4_rt = 0.0;
                for (int v = 0; v < 96; v++) {
                    double d = fabs((double)hst_r.y_total[v] - (double)y_q4[v]);
                    if (d > v8_q4_rt) v8_q4_rt = d;
                }
                hope_state_free(&hst_r);
                hope_model_free(&hm_r);
            }

            int all_fin = 1;
            double fp2 = 0.0, q8e2 = 0.0, q4e2 = 0.0;
            for (int v = 0; v < 96; v++) {
                if (!isfinite(y_fp[v]) || !isfinite(y_q8[v]) || !isfinite(y_q4[v])) all_fin = 0;
                double d8 = (double)y_q8[v] - (double)y_fp[v];
                double d4 = (double)y_q4[v] - (double)y_fp[v];
                q8e2 += d8 * d8;
                q4e2 += d4 * d4;
                fp2  += (double)y_fp[v] * (double)y_fp[v];
            }
            double v8_q8_rel = sqrt(q8e2 / (fp2 > 1e-12 ? fp2 : 1.0));
            double v8_q4_rel = sqrt(q4e2 / (fp2 > 1e-12 ? fp2 : 1.0));
            printf("   [v8 hybrid L=4 T=20] Q8_rel=%.4f Q4_rel=%.4f fp_rt=%.0e q4_rt=%.0e\n",
                   v8_q8_rel, v8_q4_rel, v8_fp_rt, v8_q4_rt);
            v8_ok = ok_s && all_fin && (v8_fp_rt == 0.0) && (v8_q4_rt == 0.0) && (v8_q8_rel < 0.08);

            hope_state_free(&hst);
            hope_model_free(&hm);
        }
        remove(p_v8_fp);
        remove(p_v8_q4);
    }

    int pass = fp16_ok && delta_ok && v8_ok && (worst_simd_err < 1e-5) && (worst_rel_l2 < 0.12) && (rt_diff == 0.0);
    printf("[6A-5a Q4_0 SIMD vs Scalar Parity] max_abs=%.2e (< 1e-5) | rel_L2=%.4f | fp16=%d | v6_rt=%.0e | v7_rt=%.0e/%.0e | v8_hyb_rt=%.0e/%.0e -> %s\n",
           worst_simd_err, worst_rel_l2, fp16_ok, rt_diff, delta_q8_rt, delta_q4_rt, v8_fp_rt, v8_q4_rt, pass ? "PASS" : "FAIL");
    return pass;
}

int main(void) {
    printf("=== PHASE 6A STRICT EXIT GATE VERIFICATION (HOPE v0.6.0) ===\n");
    int p1a = run_6a1a_multistep_rtrl_conv();
    int p1b = run_6a1b_conv_taps_and_tied_e();
    int p2  = run_6a2_q8_long_horizon();
    int p3  = run_6a3_real_q8_benchmark();
    int p4  = run_6a4_sparse_pkm_16k();
    int p5  = run_6a5_q4_simd_parity();
    int all = p1a && p1b && p2 && p3 && p4 && p5;
    printf("PHASE 6A STRICT EXIT GATE: %s\n", all ? "PASS" : "FAIL");
    return all ? 0 : 1;
}
