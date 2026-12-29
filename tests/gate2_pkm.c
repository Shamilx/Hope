#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hope/common.h"
#include "hope/pkm.h"

static void make_unit_vec(float *v, int d, HopeRng *rng) {
    for (int i = 0; i < d; i++) v[i] = hope_rng_normal_f(rng);
    hope_l2_normalize_f(v, d, 1e-8f);
}

static void make_proto_blend(float *dst, const float *proto, int d, HopeRng *rng) {
    float id[64];
    make_unit_vec(id, d, rng);
    /* Orthogonalize id against proto so proto contributes exact 50% norm energy */
    float dot = 0.0f;
    for (int i = 0; i < d; i++) dot += id[i] * proto[i];
    for (int i = 0; i < d; i++) id[i] -= dot * proto[i];
    hope_l2_normalize_f(id, d, 1e-8f);
    const float c = 0.70710678f; /* sqrt(0.5) */
    for (int i = 0; i < d; i++) dst[i] = c * proto[i] + c * id[i];
    hope_l2_normalize_f(dst, d, 1e-8f);
}

static void pkm_sigmoid_step(PkmMemory *pkm, const float *q, const float *target,
                             int n_out, float lr) {
    float logits[8], err[8];
    PkmLookup lk;
    pkm_query(pkm, q, logits, &lk);
    for (int i = 0; i < n_out; i++) {
        float p = hope_sigmoid_f(logits[i]);
        err[i] = target[i] - p;
    }
    pkm_update_sparse(pkm, &lk, err, lr, 0.0f);
}

static void pkm_eval_sigmoid(const PkmMemory *pkm, const float *q, float *probs, int n_out) {
    float logits[8];
    pkm_query(pkm, q, logits, NULL);
    for (int i = 0; i < n_out; i++) probs[i] = hope_sigmoid_f(logits[i]);
}

/* ============================================================================
 * G2-A: Continual Exception + Revision (Test 3, ZERO Replay)
 * Outputs: [fly, not_fly, wings, planet, dwarf]
 * ============================================================================ */
static int run_g2a(void) {
    HopeRng rng;
    hope_rng_seed(&rng, 20260201ULL);

    PkmConfig cfg = { 5, 0.05f, 12.0f };
    PkmMemory pkm;
    if (pkm_init(&pkm, &cfg, 9001ULL) != 0) return 0;

    float bird_proto[64];
    make_unit_vec(bird_proto, 64, &rng);

    float birds[4][64], penguin[64], pluto[64];
    for (int i = 0; i < 4; i++) make_proto_blend(birds[i], bird_proto, 64, &rng);
    make_proto_blend(penguin, bird_proto, 64, &rng);
    make_unit_vec(pluto, 64, &rng);

    const float tgt_bird[5]      = { 1.0f, 0.0f, 1.0f, 0.0f, 0.0f };
    const float tgt_penguin[5]   = { 0.0f, 1.0f, 1.0f, 0.0f, 0.0f };
    const float tgt_pluto_old[5] = { 0.0f, 0.0f, 0.0f, 1.0f, 0.0f };
    const float tgt_pluto_new[5] = { 0.0f, 0.0f, 0.0f, 0.0f, 1.0f };

    const float lr = 0.6f;

    /* Phase A: 4 birds + pluto (planet) for 20 epochs */
    for (int ep = 0; ep < 20; ep++) {
        for (int i = 0; i < 4; i++) pkm_sigmoid_step(&pkm, birds[i], tgt_bird, 5, lr);
        pkm_sigmoid_step(&pkm, pluto, tgt_pluto_old, 5, lr);
    }

    /* Phase B: ONLY penguin for 30 steps (ZERO replay) */
    for (int s = 0; s < 30; s++) {
        pkm_sigmoid_step(&pkm, penguin, tgt_penguin, 5, lr);
    }

    /* Phase C: ONLY pluto (dwarf) for 30 steps (ZERO replay) */
    for (int s = 0; s < 30; s++) {
        pkm_sigmoid_step(&pkm, pluto, tgt_pluto_new, 5, lr);
    }

    float p_peng[5], p_bird[4][5], p_pluto[5];
    pkm_eval_sigmoid(&pkm, penguin, p_peng, 5);
    for (int i = 0; i < 4; i++) pkm_eval_sigmoid(&pkm, birds[i], p_bird[i], 5);
    pkm_eval_sigmoid(&pkm, pluto, p_pluto, 5);

    int pass = (p_peng[1] > 0.70f && p_peng[0] < 0.25f && p_peng[2] > 0.70f)
            && (p_bird[0][0] > 0.70f && p_bird[1][0] > 0.70f &&
                p_bird[2][0] > 0.70f && p_bird[3][0] > 0.70f)
            && (p_pluto[4] > 0.70f && p_pluto[3] < 0.25f);

    printf("G2-A (Test 3 Continual Exception + Revision):\n");
    printf("  penguin -> fly=%.4f, not_fly=%.4f, wings=%.4f\n", p_peng[0], p_peng[1], p_peng[2]);
    printf("  birds   -> eagle_fly=%.4f, sparrow_fly=%.4f, robin_fly=%.4f, bird_fly=%.4f\n",
           p_bird[0][0], p_bird[1][0], p_bird[2][0], p_bird[3][0]);
    printf("  pluto   -> planet=%.4f, dwarf=%.4f\n", p_pluto[3], p_pluto[4]);
    printf("  G2-A RESULT: %s\n", pass ? "PASS" : "FAIL");

    pkm_free(&pkm);
    return pass;
}

/* ============================================================================
 * G2-B: 1,000-Fact Continual Store + 200-Fact Instant Revision (ZERO Replay)
 * ============================================================================ */
static int run_g2b(void) {
    const int N_FACTS = 1000;
    const int N_REV   = 200;
    const int N_CLS   = 16;

    HopeRng rng;
    hope_rng_seed(&rng, 20260202ULL);

    PkmConfig cfg = { N_CLS, 0.05f, 12.0f };
    PkmMemory pkm;
    if (pkm_init(&pkm, &cfg, 9002ULL) != 0) return 0;

    float *keys = (float *)malloc((size_t)N_FACTS * 64 * sizeof(float));
    int   *lbls = (int *)malloc((size_t)N_FACTS * sizeof(int));
    int   *rev_lbls = (int *)malloc((size_t)N_REV * sizeof(int));

    for (int i = 0; i < N_FACTS; i++) {
        make_unit_vec(keys + (size_t)i * 64, 64, &rng);
        lbls[i] = (int)(hope_rng_next_u64(&rng) % (uint64_t)N_CLS);
    }
    for (int i = 0; i < N_REV; i++) {
        int nl = (lbls[i] + 1 + (int)(hope_rng_next_u64(&rng) % (uint64_t)(N_CLS - 1))) % N_CLS;
        rev_lbls[i] = nl;
    }

    const float lr = 1.5f;
    float logits[16], probs[16], err[16];
    PkmLookup lk;

    /* Stream 0..999 sequentially (5 local steps each, ZERO replay) */
    for (int i = 0; i < N_FACTS; i++) {
        const float *q = keys + (size_t)i * 64;
        int tgt = lbls[i];
        for (int s = 0; s < 5; s++) {
            pkm_query(&pkm, q, logits, &lk);
            hope_softmax_f(logits, probs, N_CLS);
            for (int c = 0; c < N_CLS; c++) err[c] = (c == tgt ? 1.0f : 0.0f) - probs[c];
            pkm_update_sparse(&pkm, &lk, err, lr, 0.0f);
        }
    }

    /* Immediately revise 0..199 to NEW distinct classes (5 local steps each, ZERO replay of 200..999) */
    for (int i = 0; i < N_REV; i++) {
        const float *q = keys + (size_t)i * 64;
        int tgt = rev_lbls[i];
        for (int s = 0; s < 5; s++) {
            pkm_query(&pkm, q, logits, &lk);
            hope_softmax_f(logits, probs, N_CLS);
            for (int c = 0; c < N_CLS; c++) err[c] = (c == tgt ? 1.0f : 0.0f) - probs[c];
            pkm_update_sparse(&pkm, &lk, err, lr, 0.0f);
        }
    }

    int retained_ok = 0, revised_ok = 0;
    for (int i = N_REV; i < N_FACTS; i++) {
        pkm_query(&pkm, keys + (size_t)i * 64, logits, NULL);
        int pred = 0;
        for (int c = 1; c < N_CLS; c++) if (logits[c] > logits[pred]) pred = c;
        if (pred == lbls[i]) retained_ok++;
    }
    for (int i = 0; i < N_REV; i++) {
        pkm_query(&pkm, keys + (size_t)i * 64, logits, NULL);
        int pred = 0;
        for (int c = 1; c < N_CLS; c++) if (logits[c] > logits[pred]) pred = c;
        if (pred == rev_lbls[i]) revised_ok++;
    }

    double ret_pct = 100.0 * (double)retained_ok / (double)(N_FACTS - N_REV);
    double rev_pct = 100.0 * (double)revised_ok  / (double)N_REV;
    int pass = (ret_pct >= 95.0) && (rev_pct >= 95.0);

    printf("G2-B (1,000-Fact Store + 200-Fact Revision):\n");
    printf("  Retained 800 untouched: %.2f%% (%d/800)\n", ret_pct, retained_ok);
    printf("  Revised 200 updated   : %.2f%% (%d/200)\n", rev_pct, revised_ok);
    printf("  G2-B RESULT: %s\n", pass ? "PASS" : "FAIL");

    free(keys); free(lbls); free(rev_lbls);
    pkm_free(&pkm);
    return pass;
}

/* ============================================================================
 * G2-C: Honest CPU Throughput & Peak RAM (50,000 queries, D_q=64, D_out=64)
 * ============================================================================ */
static int run_g2c(void) {
    const int N_Q = 50000;
    const int D_OUT = 64;

    HopeRng rng;
    hope_rng_seed(&rng, 20260203ULL);

    PkmConfig cfg = { D_OUT, 0.05f, 12.0f };
    PkmMemory pkm;
    if (pkm_init(&pkm, &cfg, 9003ULL) != 0) return 0;

    /* Populate a small subset of values so output accumulation is non-trivial */
    for (int i = 0; i < 4096; i++) {
        pkm_slot_set_val(&pkm, (uint32_t)(i * 15), (uint16_t)(i % D_OUT), 0.25f);
    }

    /* Pre-generate 1024 query vectors to cycle through cleanly */
    float *q_pool = (float *)malloc(1024U * 64U * sizeof(float));
    for (int i = 0; i < 1024; i++) make_unit_vec(q_pool + (size_t)i * 64, 64, &rng);

    float out[64];
    double checksum = 0.0;
    int nans = 0;

    double t0 = hope_time_sec();
    for (int i = 0; i < N_Q; i++) {
        pkm_query(&pkm, q_pool + (size_t)(i & 1023) * 64, out, NULL);
        checksum += (double)out[i & 63];
        if (!isfinite(out[0])) nans++;
    }
    double dt = hope_time_sec() - t0;
    double qps = (double)N_Q / (dt > 1e-9 ? dt : 1e-9);
    double rss = hope_peak_rss_mb();

    int pass = (qps >= 1500.0) && (rss <= 64.0) && (nans == 0);
    printf("G2-C (Honest CPU Speed): %.1f queries/sec (%.3fs for %d queries, chk=%.2f) | Peak RAM: %.2f MB | nans: %d\n",
           qps, dt, N_Q, checksum, rss, nans);
    printf("  G2-C RESULT: %s\n", pass ? "PASS" : "FAIL");

    free(q_pool);
    pkm_free(&pkm);
    return pass;
}

int main(void) {
    double t0 = hope_time_sec();
    printf("=== GATE 2: 65,536-SLOT PRODUCT-KEY EXTREME SPARSE FABRIC ===\n");
    int pa = run_g2a();
    int pb = run_g2b();
    int pc = run_g2c();
    int all = pa && pb && pc;
    printf("\nGATE 2 RESULT: %s (total %.3fs)\n", all ? "PASS" : "FAIL", hope_time_sec() - t0);
    return all ? 0 : 1;
}
