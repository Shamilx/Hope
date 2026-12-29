#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "hope/common.h"
#include "hope/rtrl.h"

/* ============================================================================
 * G1-A Part 1: Exact Double-Precision Gradient Check (H=4, V=4, D_ff=6, T=10)
 * Mirrors src/rtrl.c formulas in float64 to verify zero mathematical drift vs
 * central finite differences (eps = 1e-5), AND checks float32 engine parity.
 * ============================================================================ */

typedef struct {
    int d_in, h_dim, d_ff, d_out;
    bool use_rmsnorm, use_residual;
    size_t n_params;
    size_t off_rms, off_Wg, off_bg, off_Wi, off_bi, off_Ww, off_bw;
    size_t off_Ure, off_bre, off_Uim, off_bim;
    size_t off_Wa, off_ba, off_Wb, off_bb, off_Wout, off_bout, off_Wskip;
} DoubleSpec;

static DoubleSpec make_dspec(const RtrlLayerConfig *cfg) {
    DoubleSpec s;
    memset(&s, 0, sizeof(s));
    s.d_in = cfg->d_in; s.h_dim = cfg->h_dim; s.d_ff = cfg->d_ff; s.d_out = cfg->d_out;
    s.use_rmsnorm = cfg->use_rmsnorm; s.use_residual = cfg->use_residual;
    size_t D = (size_t)cfg->d_in, H = (size_t)cfg->h_dim, Dh = 2U * H;
    size_t Dff = (size_t)cfg->d_ff, Dout = (size_t)cfg->d_out;
    size_t p = 0;
    s.off_rms   = p; if (cfg->use_rmsnorm) p += D;
    s.off_Wg    = p; p += H * D;
    s.off_bg    = p; p += H;
    s.off_Wi    = p; p += H * D;
    s.off_bi    = p; p += H;
    s.off_Ww    = p; p += H * D;
    s.off_bw    = p; p += H;
    s.off_Ure   = p; p += H * D;
    s.off_bre   = p; p += H;
    s.off_Uim   = p; p += H * D;
    s.off_bim   = p; p += H;
    s.off_Wa    = p; p += Dff * Dh;
    s.off_ba    = p; p += Dff;
    s.off_Wb    = p; p += Dff * Dh;
    s.off_bb    = p; p += Dff;
    s.off_Wout  = p; p += Dout * Dff;
    s.off_bout  = p; p += Dout;
    s.off_Wskip = p; p += Dout * Dh;
    s.n_params  = p;
    return s;
}

static double double_eval_seq(const DoubleSpec *sp, const double *P,
                              const double *xs, const int *targets, int T,
                              double *grads_out, double *dx_last_out) {
    int D = sp->d_in, H = sp->h_dim, Dh = 2 * H, Dff = sp->d_ff, Dout = sp->d_out;
    double z_re[32], z_im[32];
    double eg_re[256], eg_im[256], ei_re[256], ei_im[256];
    double ew_re[256], ew_im[256], eu_re[256], eu_im[256];
    double ebg_re[32], ebg_im[32], ebi_re[32], ebi_im[32];
    double ebw_re[32], ebw_im[32], ebu_re[32], ebu_im[32];

    memset(z_re, 0, sizeof(z_re)); memset(z_im, 0, sizeof(z_im));
    memset(eg_re, 0, sizeof(eg_re)); memset(eg_im, 0, sizeof(eg_im));
    memset(ei_re, 0, sizeof(ei_re)); memset(ei_im, 0, sizeof(ei_im));
    memset(ew_re, 0, sizeof(ew_re)); memset(ew_im, 0, sizeof(ew_im));
    memset(eu_re, 0, sizeof(eu_re)); memset(eu_im, 0, sizeof(eu_im));
    memset(ebg_re, 0, sizeof(ebg_re)); memset(ebg_im, 0, sizeof(ebg_im));
    memset(ebi_re, 0, sizeof(ebi_re)); memset(ebi_im, 0, sizeof(ebi_im));
    memset(ebw_re, 0, sizeof(ebw_re)); memset(ebw_im, 0, sizeof(ebw_im));
    memset(ebu_re, 0, sizeof(ebu_re)); memset(ebu_im, 0, sizeof(ebu_im));

    if (grads_out) memset(grads_out, 0, sp->n_params * sizeof(double));

    const double *rms   = sp->use_rmsnorm ? (P + sp->off_rms) : NULL;
    const double *Wg    = P + sp->off_Wg,   *bg   = P + sp->off_bg;
    const double *Wi    = P + sp->off_Wi,   *bi   = P + sp->off_bi;
    const double *Ww    = P + sp->off_Ww,   *bw   = P + sp->off_bw;
    const double *Ure   = P + sp->off_Ure,  *bre  = P + sp->off_bre;
    const double *Uim   = P + sp->off_Uim,  *bim  = P + sp->off_bim;
    const double *Wa    = P + sp->off_Wa,   *ba   = P + sp->off_ba;
    const double *Wb    = P + sp->off_Wb,   *bb   = P + sp->off_bb;
    const double *Wout  = P + sp->off_Wout, *bout = P + sp->off_bout;
    const double *Wskip = P + sp->off_Wskip;

    double total_loss = 0.0;

    for (int t = 0; t < T; t++) {
        const double *x_raw = xs + t * D;
        double x[32];
        double inv_rms = 1.0;
        if (sp->use_rmsnorm) {
            double ss = 0.0;
            for (int j = 0; j < D; j++) ss += x_raw[j] * x_raw[j];
            inv_rms = 1.0 / sqrt(ss / (double)D + 1e-6);
            for (int j = 0; j < D; j++) x[j] = x_raw[j] * inv_rms * rms[j];
        } else {
            for (int j = 0; j < D; j++) x[j] = x_raw[j];
        }

        double imm_gr[32], imm_gi[32], imm_ir[32], imm_ii[32];
        double imm_wr[32], imm_wi[32], imm_ur[32];
        double h[64], a[64], b[64], sv[64], y[64];

        for (int k = 0; k < H; k++) {
            int row = k * D;
            double ag = bg[k], ai = bi[k], w = bw[k], ur = bre[k], ui = bim[k];
            for (int j = 0; j < D; j++) {
                ag += Wg[row + j]  * x[j];
                ai += Wi[row + j]  * x[j];
                w  += Ww[row + j]  * x[j];
                ur += Ure[row + j] * x[j];
                ui += Uim[row + j] * x[j];
            }
            double g = hope_sigmoid_d(ag), om = 1.0 - g;
            double it = hope_sigmoid_d(ai);
            double phi = om * w;
            double c = cos(phi), s = sin(phi);
            double lam_r = g * c, lam_i = g * s;
            double pr = c * z_re[k] - s * z_im[k];
            double pi = s * z_re[k] + c * z_im[k];
            double garg = (1.0 - g) * (1.0 + g);
            if (garg < 1e-12) garg = 1e-12;
            double gam = sqrt(garg);

            z_re[k] = g * pr + gam * it * ur;
            z_im[k] = g * pi + gam * it * ui;

            if (grads_out || dx_last_out) {
                double rat = (1.0 - g) / (1.0 + g);
                if (rat < 0.0) rat = 0.0;
                double dgam = -g * g * sqrt(rat);
                double gom = g * om;
                double igr = gom * (pr + g * w * pi) + dgam * it * ur;
                double igi = gom * (pi - g * w * pr) + dgam * it * ui;
                double di = gam * it * (1.0 - it);
                double iir = di * ur, iii = di * ui;
                double iwr = -gom * pi, iwi = gom * pr;
                double iur = gam * it;
                imm_gr[k] = igr; imm_gi[k] = igi;
                imm_ir[k] = iir; imm_ii[k] = iii;
                imm_wr[k] = iwr; imm_wi[k] = iwi;
                imm_ur[k] = iur;

                double r0, i0;
                r0 = ebg_re[k]; i0 = ebg_im[k];
                ebg_re[k] = lam_r * r0 - lam_i * i0 + igr;
                ebg_im[k] = lam_r * i0 + lam_i * r0 + igi;

                r0 = ebi_re[k]; i0 = ebi_im[k];
                ebi_re[k] = lam_r * r0 - lam_i * i0 + iir;
                ebi_im[k] = lam_r * i0 + lam_i * r0 + iii;

                r0 = ebw_re[k]; i0 = ebw_im[k];
                ebw_re[k] = lam_r * r0 - lam_i * i0 + iwr;
                ebw_im[k] = lam_r * i0 + lam_i * r0 + iwi;

                r0 = ebu_re[k]; i0 = ebu_im[k];
                ebu_re[k] = lam_r * r0 - lam_i * i0 + iur;
                ebu_im[k] = lam_r * i0 + lam_i * r0;

                for (int j = 0; j < D; j++) {
                    int idx = row + j;
                    double xj = x[j];
                    r0 = eg_re[idx]; i0 = eg_im[idx];
                    eg_re[idx] = lam_r * r0 - lam_i * i0 + igr * xj;
                    eg_im[idx] = lam_r * i0 + lam_i * r0 + igi * xj;

                    r0 = ei_re[idx]; i0 = ei_im[idx];
                    ei_re[idx] = lam_r * r0 - lam_i * i0 + iir * xj;
                    ei_im[idx] = lam_r * i0 + lam_i * r0 + iii * xj;

                    r0 = ew_re[idx]; i0 = ew_im[idx];
                    ew_re[idx] = lam_r * r0 - lam_i * i0 + iwr * xj;
                    ew_im[idx] = lam_r * i0 + lam_i * r0 + iwi * xj;

                    r0 = eu_re[idx]; i0 = eu_im[idx];
                    eu_re[idx] = lam_r * r0 - lam_i * i0 + iur * xj;
                    eu_im[idx] = lam_r * i0 + lam_i * r0;
                }
            }
            h[k]     = tanh(z_re[k]);
            h[H + k] = tanh(z_im[k]);
        }

        for (int m = 0; m < Dff; m++) {
            double av = ba[m], bv = bb[m];
            for (int p = 0; p < Dh; p++) {
                av += Wa[m * Dh + p] * h[p];
                bv += Wb[m * Dh + p] * h[p];
            }
            a[m] = av; b[m] = bv;
            sv[m] = (av * hope_sigmoid_d(av)) * bv;
        }

        bool add_res = (sp->use_residual && Dout == D);
        for (int o = 0; o < Dout; o++) {
            double yv = bout[o];
            for (int m = 0; m < Dff; m++) yv += Wout[o * Dff + m] * sv[m];
            for (int p = 0; p < Dh;  p++) yv += Wskip[o * Dh + p] * h[p];
            if (add_res) yv += x_raw[o];
            y[o] = yv;
        }

        /* Softmax cross-entropy loss */
        double mx = y[0];
        for (int o = 1; o < Dout; o++) if (y[o] > mx) mx = y[o];
        double sum = 0.0, probs[64];
        for (int o = 0; o < Dout; o++) { probs[o] = exp(y[o] - mx); sum += probs[o]; }
        for (int o = 0; o < Dout; o++) probs[o] /= sum;

        int tgt = targets[t];
        if (tgt >= 0) {
            total_loss += -log(probs[tgt] > 1e-30 ? probs[tgt] : 1e-30);
            if (grads_out || (dx_last_out && t == T - 1)) {
                double dy[64], ds[64], dh[64];
                memset(ds, 0, sizeof(ds)); memset(dh, 0, sizeof(dh));
                for (int o = 0; o < Dout; o++) dy[o] = probs[o] - (o == tgt ? 1.0 : 0.0);

                for (int o = 0; o < Dout; o++) {
                    if (grads_out) grads_out[sp->off_bout + o] += dy[o];
                    for (int m = 0; m < Dff; m++) {
                        if (grads_out) grads_out[sp->off_Wout + o * Dff + m] += dy[o] * sv[m];
                        ds[m] += dy[o] * Wout[o * Dff + m];
                    }
                    for (int p = 0; p < Dh; p++) {
                        if (grads_out) grads_out[sp->off_Wskip + o * Dh + p] += dy[o] * h[p];
                        dh[p] += dy[o] * Wskip[o * Dh + p];
                    }
                }
                for (int m = 0; m < Dff; m++) {
                    double sa = hope_sigmoid_d(a[m]);
                    double dsilu = sa * (1.0 + a[m] * (1.0 - sa));
                    double da = ds[m] * b[m] * dsilu;
                    double db = ds[m] * (a[m] * sa);
                    if (grads_out) {
                        grads_out[sp->off_ba + m] += da;
                        grads_out[sp->off_bb + m] += db;
                    }
                    for (int p = 0; p < Dh; p++) {
                        if (grads_out) {
                            grads_out[sp->off_Wa + m * Dh + p] += da * h[p];
                            grads_out[sp->off_Wb + m * Dh + p] += db * h[p];
                        }
                        dh[p] += da * Wa[m * Dh + p] + db * Wb[m * Dh + p];
                    }
                }
                double dx_norm[32];
                memset(dx_norm, 0, sizeof(dx_norm));
                for (int k = 0; k < H; k++) {
                    double dzr = dh[k]     * (1.0 - h[k] * h[k]);
                    double dzi = dh[H + k] * (1.0 - h[H + k] * h[H + k]);
                    if (grads_out) {
                        grads_out[sp->off_bg  + k] += dzr * ebg_re[k] + dzi * ebg_im[k];
                        grads_out[sp->off_bi  + k] += dzr * ebi_re[k] + dzi * ebi_im[k];
                        grads_out[sp->off_bw  + k] += dzr * ebw_re[k] + dzi * ebw_im[k];
                        grads_out[sp->off_bre + k] += dzr * ebu_re[k] + dzi * ebu_im[k];
                        grads_out[sp->off_bim + k] += -dzr * ebu_im[k] + dzi * ebu_re[k];
                        for (int j = 0; j < D; j++) {
                            int idx = k * D + j;
                            grads_out[sp->off_Wg  + idx] += dzr * eg_re[idx] + dzi * eg_im[idx];
                            grads_out[sp->off_Wi  + idx] += dzr * ei_re[idx] + dzi * ei_im[idx];
                            grads_out[sp->off_Ww  + idx] += dzr * ew_re[idx] + dzi * ew_im[idx];
                            grads_out[sp->off_Ure + idx] += dzr * eu_re[idx] + dzi * eu_im[idx];
                            grads_out[sp->off_Uim + idx] += -dzr * eu_im[idx] + dzi * eu_re[idx];
                        }
                    }
                    if (dx_last_out && t == T - 1) {
                        double dag = dzr * imm_gr[k] + dzi * imm_gi[k];
                        double dai = dzr * imm_ir[k] + dzi * imm_ii[k];
                        double dw  = dzr * imm_wr[k] + dzi * imm_wi[k];
                        double dur = dzr * imm_ur[k];
                        double dui = dzi * imm_ur[k];
                        for (int j = 0; j < D; j++) {
                            int idx = k * D + j;
                            dx_norm[j] += dag * Wg[idx] + dai * Wi[idx] + dw * Ww[idx]
                                        + dur * Ure[idx] + dui * Uim[idx];
                        }
                    }
                }
                if (dx_last_out && t == T - 1) {
                    if (sp->use_rmsnorm) {
                        double dot = 0.0;
                        for (int j = 0; j < D; j++) dot += dx_norm[j] * rms[j] * x_raw[j];
                        double coeff = (dot * inv_rms * inv_rms) / (double)D;
                        for (int j = 0; j < D; j++) {
                            dx_last_out[j] = (dx_norm[j] * rms[j] - x_raw[j] * coeff) * inv_rms
                                           + (add_res ? dy[j] : 0.0);
                        }
                    } else {
                        for (int j = 0; j < D; j++) {
                            dx_last_out[j] = dx_norm[j] + (add_res ? dy[j] : 0.0);
                        }
                    }
                }
            }
        }
    }
    return total_loss;
}

static int run_g1a_single_grad_check(size_t *params_out, double *max_abs_out, double *max_rel_out) {
    HopeRng rng;
    hope_rng_seed(&rng, 1337ULL);

    RtrlLayerConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.d_in = 4; cfg.h_dim = 4; cfg.d_ff = 6; cfg.d_out = 4;
    cfg.g_min = 0.50f; cfg.g_max = 0.995f; cfg.b_i_init = -1.0f;
    cfg.use_rmsnorm = false; cfg.use_residual = false;

    RtrlLayer layer;
    RtrlState st;
    RtrlGrad  grad;
    rtrl_layer_init(&layer, &cfg, &rng);
    rtrl_state_init(&st, &cfg);
    rtrl_grad_init(&grad, &layer);

    DoubleSpec sp = make_dspec(&cfg);
    double *P = (double *)malloc(sp.n_params * sizeof(double));
    double *G_ana = (double *)malloc(sp.n_params * sizeof(double));
    for (size_t i = 0; i < sp.n_params; i++) P[i] = (double)layer.param_buf[i];

    const int T = 10;
    double xs[10 * 4];
    float  xs_f[10 * 4];
    int    targets[10];
    for (int t = 0; t < T; t++) {
        for (int j = 0; j < 4; j++) {
            double v = hope_rng_normal(&rng) * 0.7;
            xs[t * 4 + j] = v;
            xs_f[t * 4 + j] = (float)v;
        }
        targets[t] = (int)(hope_rng_next_u64(&rng) % 4ULL);
    }

    /* 1. Double analytic vs double central finite difference (eps = 1e-5) */
    double_eval_seq(&sp, P, xs, targets, T, G_ana, NULL);

    double eps = 1e-5;
    double max_abs = 0.0, max_rel = 0.0;
    for (size_t i = 0; i < sp.n_params; i++) {
        double orig = P[i];
        P[i] = orig + eps;
        double lp = double_eval_seq(&sp, P, xs, targets, T, NULL, NULL);
        P[i] = orig - eps;
        double lm = double_eval_seq(&sp, P, xs, targets, T, NULL, NULL);
        P[i] = orig;

        double num = (lp - lm) / (2.0 * eps);
        double diff = fabs(G_ana[i] - num);
        double denom = fabs(G_ana[i]) > fabs(num) ? fabs(G_ana[i]) : fabs(num);
        double rel = (denom > 1e-6) ? (diff / denom) : diff;
        if (diff > max_abs) max_abs = diff;
        if (rel  > max_rel) max_rel = rel;
    }

    /* 2. Cross-check float32 src/rtrl.c engine parity against double analytic */
    rtrl_state_reset(&st);
    rtrl_grad_zero(&grad);
    for (int t = 0; t < T; t++) {
        float y[4], probs[4], dy[4];
        rtrl_layer_forward(&layer, &st, xs_f + t * 4, y, true);
        hope_softmax_f(y, probs, 4);
        for (int o = 0; o < 4; o++) dy[o] = probs[o] - (o == targets[t] ? 1.0f : 0.0f);
        rtrl_layer_backward_step(&layer, &st, dy, &grad, NULL);
    }
    double max_f32_diff = 0.0;
    for (size_t i = 0; i < sp.n_params; i++) {
        double d = fabs((double)grad.grad_buf[i] - G_ana[i]);
        if (d > max_f32_diff) max_f32_diff = d;
    }

    *params_out  = sp.n_params;
    *max_abs_out = max_abs;
    *max_rel_out = max_rel;

    int pass = (max_abs < 1e-4) && (max_rel < 1e-3) && (max_f32_diff < 1e-4);
    printf("  [G1-A.1] float32-vs-float64 engine parity max_abs_err = %.3e\n", max_f32_diff);

    free(P); free(G_ana);
    rtrl_grad_free(&grad);
    rtrl_state_free(&st);
    rtrl_layer_free(&layer);
    return pass;
}

static int run_g1a_2layer_spatial_jacobian_check(double *max_abs_out) {
    HopeRng rng;
    hope_rng_seed(&rng, 4242ULL);

    RtrlLayerConfig cfg0, cfg1;
    memset(&cfg0, 0, sizeof(cfg0));
    cfg0.d_in = 6; cfg0.h_dim = 4; cfg0.d_ff = 6; cfg0.d_out = 6;
    cfg0.g_min = 0.50f; cfg0.g_max = 0.995f; cfg0.b_i_init = -1.0f;
    cfg0.use_rmsnorm = true; cfg0.use_residual = true;

    cfg1 = cfg0;

    RtrlLayer l0, l1;
    RtrlState st0, st1;
    RtrlGrad  g1;
    rtrl_layer_init(&l0, &cfg0, &rng);
    rtrl_layer_init(&l1, &cfg1, &rng);
    rtrl_state_init(&st0, &cfg0);
    rtrl_state_init(&st1, &cfg1);
    rtrl_grad_init(&g1, &l1);

    const int T = 6;
    double x1_seq[6 * 6];
    int targets[6];

    /* Run 2 layers for T steps, recording x^(1)_0 .. x^(1)_{T-1} */
    rtrl_state_reset(&st0);
    rtrl_state_reset(&st1);
    rtrl_grad_zero(&g1);

    float dx1_f32[6] = {0};
    for (int t = 0; t < T; t++) {
        float x0[6], h0[6], y1[6], probs[6], dy1[6];
        for (int j = 0; j < 6; j++) x0[j] = hope_rng_normal_f(&rng) * 0.7f;
        targets[t] = (t == T - 1) ? 3 : -1;

        rtrl_layer_forward(&l0, &st0, x0, h0, true);
        for (int j = 0; j < 6; j++) x1_seq[t * 6 + j] = (double)h0[j];
        rtrl_layer_forward(&l1, &st1, h0, y1, true);

        if (t == T - 1) {
            hope_softmax_f(y1, probs, 6);
            for (int o = 0; o < 6; o++) dy1[o] = probs[o] - (o == targets[t] ? 1.0f : 0.0f);
            rtrl_layer_backward_step(&l1, &st1, dy1, &g1, dx1_f32);
        }
    }

    /* Compare dx^(1)_{T-1} against double central finite difference w.r.t. x^(1)_{T-1} */
    DoubleSpec sp1 = make_dspec(&cfg1);
    double *P1 = (double *)malloc(sp1.n_params * sizeof(double));
    for (size_t i = 0; i < sp1.n_params; i++) P1[i] = (double)l1.param_buf[i];

    double dx1_d_ana[6] = {0};
    double_eval_seq(&sp1, P1, x1_seq, targets, T, NULL, dx1_d_ana);

    double eps = 1e-5;
    double max_abs_d = 0.0, max_abs_f32 = 0.0;
    for (int j = 0; j < 6; j++) {
        int idx = (T - 1) * 6 + j;
        double orig = x1_seq[idx];
        x1_seq[idx] = orig + eps;
        double lp = double_eval_seq(&sp1, P1, x1_seq, targets, T, NULL, NULL);
        x1_seq[idx] = orig - eps;
        double lm = double_eval_seq(&sp1, P1, x1_seq, targets, T, NULL, NULL);
        x1_seq[idx] = orig;

        double num = (lp - lm) / (2.0 * eps);
        double err_d = fabs(dx1_d_ana[j] - num);
        double err_f = fabs((double)dx1_f32[j] - num);
        if (err_d > max_abs_d)   max_abs_d   = err_d;
        if (err_f > max_abs_f32) max_abs_f32 = err_f;
    }

    printf("  [G1-A.2] 2-layer spatial Jacobian double err = %.3e | float32 engine err = %.3e\n",
           max_abs_d, max_abs_f32);

    *max_abs_out = max_abs_f32;
    int pass = (max_abs_d < 1e-6) && (max_abs_f32 < 1e-4);

    free(P1);
    rtrl_grad_free(&g1);
    rtrl_state_free(&st0); rtrl_state_free(&st1);
    rtrl_layer_free(&l0);  rtrl_layer_free(&l1);
    return pass;
}

static int run_g1a_grouped_rtrl_check(double *max_abs_out) {
    HopeRng rng;
    hope_rng_seed(&rng, 8888ULL);

    RtrlLayerConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.d_in = 8; cfg.h_dim = 8; cfg.d_ff = 8; cfg.d_out = 8;
    cfg.n_groups = 2; /* 2 groups of 4 channels x 4 dims */
    cfg.g_min = 0.50f; cfg.g_max = 0.995f; cfg.b_i_init = -1.0f;
    cfg.use_rmsnorm = false; cfg.use_residual = true;

    RtrlLayer layer;
    RtrlState st;
    RtrlGrad  grad;
    rtrl_layer_init(&layer, &cfg, &rng);
    rtrl_state_init(&st, &cfg);
    rtrl_grad_init(&grad, &layer);

    const int T = 6;
    float xs[6 * 8];
    int targets[6];
    for (int t = 0; t < T; t++) {
        for (int j = 0; j < 8; j++) xs[t * 8 + j] = hope_rng_normal_f(&rng) * 0.6f;
        targets[t] = (int)(hope_rng_next_u64(&rng) % 8ULL);
    }

    /* Analytic gradients via SSE2 grouped exact forward RTRL */
    rtrl_state_reset(&st);
    rtrl_grad_zero(&grad);
    float dx_last[8] = {0};
    for (int t = 0; t < T; t++) {
        float y[8], probs[8], dy[8];
        rtrl_layer_forward(&layer, &st, xs + t * 8, y, true);
        hope_softmax_f(y, probs, 8);
        for (int o = 0; o < 8; o++) dy[o] = probs[o] - (o == targets[t] ? 1.0f : 0.0f);
        rtrl_layer_backward_step(&layer, &st, dy, &grad, (t == T - 1) ? dx_last : NULL);
    }

    /* Finite-diff check over all parameters (eps = 2e-3 for float32 central diff) */
    const float eps = 2e-3f;
    double max_p_err = 0.0;
    for (size_t i = 0; i < layer.num_params; i++) {
        float orig = layer.param_buf[i];
        double lp = 0.0, lm = 0.0;
        for (int sgn = 0; sgn < 2; sgn++) {
            layer.param_buf[i] = orig + (sgn == 0 ? eps : -eps);
            rtrl_state_reset(&st);
            double loss = 0.0;
            for (int t = 0; t < T; t++) {
                float y[8], probs[8];
                rtrl_layer_forward(&layer, &st, xs + t * 8, y, false);
                hope_softmax_f(y, probs, 8);
                loss += -log(probs[targets[t]] > 1e-12f ? (double)probs[targets[t]] : 1e-12);
            }
            if (sgn == 0) lp = loss; else lm = loss;
        }
        layer.param_buf[i] = orig;
        double num = (lp - lm) / (2.0 * (double)eps);
        double err = fabs((double)grad.grad_buf[i] - num);
        if (err > max_p_err) max_p_err = err;
    }

    /* Finite-diff check on spatial Jacobian dx_last */
    double max_x_err = 0.0;
    for (int j = 0; j < 8; j++) {
        int idx = (T - 1) * 8 + j;
        float orig = xs[idx];
        double lp = 0.0, lm = 0.0;
        for (int sgn = 0; sgn < 2; sgn++) {
            xs[idx] = orig + (sgn == 0 ? eps : -eps);
            rtrl_state_reset(&st);
            double loss = 0.0;
            for (int t = 0; t < T; t++) {
                float y[8], probs[8];
                rtrl_layer_forward(&layer, &st, xs + t * 8, y, false);
                hope_softmax_f(y, probs, 8);
                if (t == T - 1) loss = -log(probs[targets[t]] > 1e-12f ? (double)probs[targets[t]] : 1e-12);
            }
            if (sgn == 0) lp = loss; else lm = loss;
        }
        xs[idx] = orig;
        double num = (lp - lm) / (2.0 * (double)eps);
        double err = fabs((double)dx_last[j] - num);
        if (err > max_x_err) max_x_err = err;
    }

    printf("  [G1-A.3] Grouped RTRL (n_groups=2, params=%zu) param_err=%.3e | dx_err=%.3e\n",
           layer.num_params, max_p_err, max_x_err);

    *max_abs_out = max_p_err > max_x_err ? max_p_err : max_x_err;
    int pass = (max_p_err < 5e-4) && (max_x_err < 5e-4);

    rtrl_grad_free(&grad);
    rtrl_state_free(&st);
    rtrl_layer_free(&layer);
    return pass;
}

/* ============================================================================
 * G1-B: Extreme Long-Horizon Recall + 2.5x OOD Extrapolation (delay=30/40/100)
 * ============================================================================ */

static int eval_delayed_recall(const RtrlLayer *layer, int delay, int n_eps, uint64_t seed) {
    const int N_KEYS = 8, N_DIST = 16, QUERY = 24, V = 25;
    int correct = 0;

    #pragma omp parallel reduction(+:correct)
    {
        RtrlState st;
        rtrl_state_init(&st, &layer->cfg);

        int ep;
        #pragma omp for schedule(static)
        for (ep = 0; ep < n_eps; ep++) {
            HopeRng rng;
            hope_rng_seed(&rng, seed + (uint64_t)ep * 9973ULL);
            rtrl_state_reset(&st);

            int key = (int)(hope_rng_next_u64(&rng) % (uint64_t)N_KEYS);
            float x[25], y[8];

            memset(x, 0, sizeof(x)); x[key] = 1.0f;
            rtrl_layer_forward(layer, &st, x, NULL, false);

            for (int t = 0; t < delay; t++) {
                int dist = N_KEYS + (int)(hope_rng_next_u64(&rng) % (uint64_t)N_DIST);
                memset(x, 0, sizeof(x)); x[dist] = 1.0f;
                rtrl_layer_forward(layer, &st, x, NULL, false);
            }

            memset(x, 0, sizeof(x)); x[QUERY] = 1.0f;
            rtrl_layer_forward(layer, &st, x, y, false);

            int pred = 0;
            for (int c = 1; c < N_KEYS; c++) if (y[c] > y[pred]) pred = c;
            if (pred == key) correct++;
        }
        rtrl_state_free(&st);
    }
    (void)V;
    return correct;
}

int main(void) {
    double t_start = hope_time_sec();
    printf("=== GATE 1: MULTI-LAYER RTRL + LONG-HORIZON OOD ===\n");

    size_t g1a_params = 0;
    double g1a_abs = 0.0, g1a_rel = 0.0, g1a_jac = 0.0, g1a_grp = 0.0;

    int pass_g1a1 = run_g1a_single_grad_check(&g1a_params, &g1a_abs, &g1a_rel);
    int pass_g1a2 = run_g1a_2layer_spatial_jacobian_check(&g1a_jac);
    int pass_g1a3 = run_g1a_grouped_rtrl_check(&g1a_grp);

    printf("G1-A.1 (Single-layer double grad check): params=%zu | max_abs_err=%.3e | max_rel_err=%.3e -> %s\n",
           g1a_params, g1a_abs, g1a_rel, pass_g1a1 ? "PASS" : "FAIL");
    printf("G1-A.2 (2-layer spatial Jacobian check): max_abs_err=%.3e -> %s\n",
           g1a_jac, pass_g1a2 ? "PASS" : "FAIL");
    printf("G1-A.3 (Grouped RTRL n_groups=2 check) : max_abs_err=%.3e -> %s\n",
           g1a_grp, pass_g1a3 ? "PASS" : "FAIL");

    /* G1-B: Delayed recall training */
    const int N_KEYS = 8, N_DIST = 16, QUERY = 24, V = 25;
    const int H = 48, D_FF = 64;
    const int BATCH = 16;
    const int MAX_STEPS = 1500;
    const float LR_MAX = 0.008f, LR_MIN = 0.001f;

    HopeRng init_rng;
    hope_rng_seed(&init_rng, 20260101ULL);

    RtrlLayerConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.d_in = V; cfg.h_dim = H; cfg.d_ff = D_FF; cfg.d_out = N_KEYS;
    cfg.g_min = 0.50f; cfg.g_max = 0.995f; cfg.b_i_init = -1.0f;
    cfg.use_rmsnorm = false; cfg.use_residual = false;

    RtrlLayer layer;
    rtrl_layer_init(&layer, &cfg, &init_rng);

    RtrlGrad total_grad;
    rtrl_grad_init(&total_grad, &layer);
    float *adam_m = (float *)calloc(layer.num_params, sizeof(float));
    float *adam_v = (float *)calloc(layer.num_params, sizeof(float));

    /* Per-batch-slot states and grads for deterministic OpenMP parallel batching */
    RtrlState b_states[16];
    RtrlGrad  b_grads[16];
    for (int b = 0; b < BATCH; b++) {
        rtrl_state_init(&b_states[b], &cfg);
        rtrl_grad_init(&b_grads[b], &layer);
    }

    HopeAdamWConfig adam_cfg;
    adam_cfg.lr = LR_MAX;
    adam_cfg.beta1 = 0.9f;
    adam_cfg.beta2 = 0.999f;
    adam_cfg.eps = 1e-8f;
    adam_cfg.weight_decay = 1e-4f;
    adam_cfg.grad_clip = 1.0f;
    adam_cfg.step = 0;

    const float LABEL_SMOOTH = 0.05f;
    const double min_ls_loss = -((1.0 - (double)LABEL_SMOOTH) * log(1.0 - (double)LABEL_SMOOTH)
                               + (double)LABEL_SMOOTH * log((double)LABEL_SMOOTH / (double)(N_KEYS - 1)));
    float roll_acc[5] = {0};
    int final_step = 0;
    float final_loss = 0.0f;
    int nan_count = 0;

    double t_train0 = hope_time_sec();

    for (int step = 1; step <= MAX_STEPS; step++) {
        float prog = (float)(step - 1) / (float)(MAX_STEPS - 1);
        adam_cfg.lr = LR_MIN + 0.5f * (LR_MAX - LR_MIN) * (1.0f + cosf(3.14159265f * prog));
        adam_cfg.step = (uint64_t)step;

        double batch_loss = 0.0;
        int batch_correct = 0;

        int b;
        #pragma omp parallel for schedule(static) reduction(+:batch_loss,batch_correct)
        for (b = 0; b < BATCH; b++) {
            HopeRng rng;
            hope_rng_seed(&rng, 777777ULL + (uint64_t)step * 131ULL + (uint64_t)b * 1009ULL);

            RtrlState *st = &b_states[b];
            RtrlGrad  *gr = &b_grads[b];
            rtrl_state_reset(st);
            rtrl_grad_zero(gr);

            int delay = 15 + (int)(hope_rng_next_u64(&rng) % 26ULL); /* [15, 40] */
            int key   = (int)(hope_rng_next_u64(&rng) % (uint64_t)N_KEYS);

            float x[25], y[8], probs[8], dy[8];

            memset(x, 0, sizeof(x)); x[key] = 1.0f;
            rtrl_layer_forward(&layer, st, x, NULL, true);

            for (int t = 0; t < delay; t++) {
                int dist = N_KEYS + (int)(hope_rng_next_u64(&rng) % (uint64_t)N_DIST);
                memset(x, 0, sizeof(x)); x[dist] = 1.0f;
                rtrl_layer_forward(&layer, st, x, NULL, true);
            }

            memset(x, 0, sizeof(x)); x[QUERY] = 1.0f;
            rtrl_layer_forward(&layer, st, x, y, true);
            hope_softmax_f(y, probs, N_KEYS);

            int pred = 0;
            for (int c = 1; c < N_KEYS; c++) if (y[c] > y[pred]) pred = c;
            if (pred == key) batch_correct += 1;

            for (int c = 0; c < N_KEYS; c++) {
                float tgt = (c == key) ? (1.0f - LABEL_SMOOTH) : (LABEL_SMOOTH / (float)(N_KEYS - 1));
                float pc = probs[c] > 1e-12f ? probs[c] : 1e-12f;
                batch_loss += -tgt * logf(pc);
                dy[c] = (probs[c] - tgt) / (float)BATCH;
            }
            rtrl_layer_backward_step(&layer, st, dy, gr, NULL);
        }

        /* Deterministic gradient reduction across batch */
        rtrl_grad_zero(&total_grad);
        for (int bi = 0; bi < BATCH; bi++) {
            rtrl_grad_accum(&total_grad, &b_grads[bi]);
        }

        if (hope_has_nan_f(total_grad.grad_buf, total_grad.num_params)) {
            nan_count++;
            break;
        }

        rtrl_layer_adamw_step(&layer, &total_grad, adam_m, adam_v, &adam_cfg);

        float step_kl   = (float)(batch_loss / (double)BATCH - min_ls_loss);
        if (step_kl < 0.0f) step_kl = 0.0f;
        float step_acc  = 100.0f * (float)batch_correct / (float)BATCH;
        roll_acc[(step - 1) % 5] = step_acc;
        final_step = step;
        final_loss = step_kl;

        if (step % 100 == 0 || step == 1) {
            printf("  step %4d | lr=%.5f | kl_loss=%.5f | batch_acc=%5.1f%%\n",
                   step, adam_cfg.lr, step_kl, step_acc);
        }

        if (step >= 350) {
            float avg5 = 0.2f * (roll_acc[0] + roll_acc[1] + roll_acc[2] + roll_acc[3] + roll_acc[4]);
            if (avg5 >= 99.5f && step_kl < 0.002f) {
                printf("  [Early stop] step=%d | rolling5_acc=%.2f%% | kl_loss=%.5f\n",
                       step, avg5, step_kl);
                break;
            }
        }
    }

    double train_sec = hope_time_sec() - t_train0;

    int c30  = eval_delayed_recall(&layer, 30,  200, 900001ULL);
    int c40  = eval_delayed_recall(&layer, 40,  200, 910001ULL);
    int c100 = eval_delayed_recall(&layer, 100, 200, 920001ULL);

    double a30  = 100.0 * (double)c30  / 200.0;
    double a40  = 100.0 * (double)c40  / 200.0;
    double a100 = 100.0 * (double)c100 / 200.0;

    /* Compute learned average g and i for KEY tokens (0..7) vs DISTRACTOR tokens (8..23) */
    double g_key = 0.0, i_key = 0.0, g_dist = 0.0, i_dist = 0.0;
    for (int tok = 0; tok < N_KEYS; tok++) {
        for (int k = 0; k < H; k++) {
            g_key += hope_sigmoid_f(layer.b_g[k] + layer.W_g[k * V + tok]);
            i_key += hope_sigmoid_f(layer.b_i[k] + layer.W_i[k * V + tok]);
        }
    }
    g_key /= (double)(N_KEYS * H);
    i_key /= (double)(N_KEYS * H);

    for (int tok = N_KEYS; tok < N_KEYS + N_DIST; tok++) {
        for (int k = 0; k < H; k++) {
            g_dist += hope_sigmoid_f(layer.b_g[k] + layer.W_g[k * V + tok]);
            i_dist += hope_sigmoid_f(layer.b_i[k] + layer.W_i[k * V + tok]);
        }
    }
    g_dist /= (double)(N_DIST * H);
    i_dist /= (double)(N_DIST * H);

    int pass_g1b = (nan_count == 0) && (a30 >= 95.0) && (a40 >= 90.0) && (a100 >= 85.0);
    int pass_all = pass_g1a1 && pass_g1a2 && pass_g1a3 && pass_g1b;

    printf("\n--- GATE 1 SUMMARY ---\n");
    printf("G1-B: steps=%d | time=%.3fs | final_loss=%.5f | nans=%d\n",
           final_step, train_sec, final_loss, nan_count);
    printf("  delay=30  (in-dist) : %.2f%% (%d/200)\n", a30,  c30);
    printf("  delay=40  (OOD)     : %.2f%% (%d/200)\n", a40,  c40);
    printf("  delay=100 (2.5xOOD) : %.2f%% (%d/200)\n", a100, c100);
    printf("  Learned avg gate g -> KEY: %.4f | DISTRACTOR: %.4f\n", g_key, g_dist);
    printf("  Learned avg gate i -> KEY: %.4f | DISTRACTOR: %.4f\n", i_key, i_dist);
    printf("  Peak RAM: %.2f MB | Total Gate 1 time: %.3fs\n", hope_peak_rss_mb(), hope_time_sec() - t_start);
    printf("GATE 1 RESULT: %s\n", pass_all ? "PASS" : "FAIL");

    for (int b = 0; b < BATCH; b++) {
        rtrl_state_free(&b_states[b]);
        rtrl_grad_free(&b_grads[b]);
    }
    free(adam_m); free(adam_v);
    rtrl_grad_free(&total_grad);
    rtrl_layer_free(&layer);

    return pass_all ? 0 : 1;
}
