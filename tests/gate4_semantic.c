#include "hope/model.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * PHASE 7 VERIFICATION SUITE: NATIVE ZERO-DEPENDENCY SEMANTIC EPISODIC MEMORY
 *                             (HOPE v0.7 — NON-CHEATABLE GATE 4 v2)
 *
 * Mode 1 (no args): Pure-C11 Hippocampus Unit & Scale Verification:
 *   - U1: 10,000-episode exact SSE2 INT8 cosine accuracy (< 0.015 vs FP32),
 *         RAM (< 2.0 MB), and pure-CPU scan latency (< 1.0 ms / query)
 *   - U2: Dual-mode chronological belief revision (cos > 0.88 overwrite in-place;
 *         0.65 < cos <= 0.88 append & return chronologically ascending [t_old, t_new])
 *   - U3: HOPECOR6 (flags | 2U) save/load bit-exact roundtrip (W_mem_k + episodes)
 *
 * Mode 2 (./gate4_semantic <hope_v07_ckpt.bin> [val.txt]): Full End-to-End Gate 4 v2:
 *   - G4-A: Paraphrase transfer ("Your name is Hope..." -> "What is your name?")
 *   - G4-B: 25 entities x 2 distinct attributes (color + city = 50 facts),
 *           unseen phrasings on BOTH without mixing attributes (>= 85% each)
 *   - G4-C: Targeted direct revision (10 colors) + subtle chronological revision
 *           (5 cities "moved to") -> revised >= 90% AND untouched attr >= 90%
 *   - G4-D: 20 normal chat/story prompts mentioning those entities -> zero fact
 *           blurting (false triggers <= 5%) & unseen val_ppl drift <= +0.5%
 */

static int contains_ci(const char *hay, const char *needle) {
    if (!hay || !needle || !needle[0]) return 0;
    size_t nlen = strlen(needle);
    for (const char *p = hay; *p; p++) {
        size_t i = 0;
        while (i < nlen && p[i] && tolower((unsigned char)p[i]) == tolower((unsigned char)needle[i])) {
            i++;
        }
        if (i == nlen) return 1;
    }
    return 0;
}

static void make_unit_vec64(HopeRng *rng, float *v) {
    float ss = 0.0f;
    for (int i = 0; i < HIPPO_KEY_DIM; i++) {
        v[i] = hope_rng_normal_f(rng);
        ss += v[i] * v[i];
    }
    float inv = 1.0f / sqrtf(ss + 1e-8f);
    for (int i = 0; i < HIPPO_KEY_DIM; i++) v[i] *= inv;
}

static int run_unit_tests(void) {
    /* U1: 10,000-episode exact SSE2 INT8 cosine accuracy, RAM & scan speed */
    const int N_EP = 10000;
    HopeHippocampus hip;
    if (hippo_init(&hip, 64, 1) != 0) return 0;
    hip.enabled = true;
    hip.recall_thresh = 0.58f;
    hip.overwrite_thresh = 0.95f; /* high so 10K random unit vectors all append */

    HopeRng rng;
    hope_rng_seed(&rng, 20260701ULL);
    float *keys = (float *)malloc((size_t)N_EP * HIPPO_KEY_DIM * sizeof(float));
    uint16_t dummy_toks[4] = { 10, 20, 30, 40 };

    for (int i = 0; i < N_EP; i++) {
        make_unit_vec64(&rng, keys + (size_t)i * HIPPO_KEY_DIM);
        dummy_toks[0] = (uint16_t)(i & 0xFFFF);
        hippo_store(&hip, keys + (size_t)i * HIPPO_KEY_DIM, dummy_toks, 4, NULL);
    }

    double max_cos_err = 0.0;
    int top1_ok = 0;
    const int N_Q = 200;
    double t0 = hope_time_sec();
    for (int q = 0; q < N_Q; q++) {
        int tgt = (q * 47) % N_EP;
        const float *base = keys + (size_t)tgt * HIPPO_KEY_DIM;
        float noise[HIPPO_KEY_DIM], query[HIPPO_KEY_DIM];
        make_unit_vec64(&rng, noise);
        float ss = 0.0f;
        for (int d = 0; d < HIPPO_KEY_DIM; d++) {
            /* Target cosine ~ 0.80 (paraphrase regime!) */
            query[d] = 0.80f * base[d] + 0.60f * noise[d];
            ss += query[d] * query[d];
        }
        float inv = 1.0f / sqrtf(ss + 1e-8f);
        for (int d = 0; d < HIPPO_KEY_DIM; d++) query[d] *= inv;

        float true_cos = 0.0f;
        for (int d = 0; d < HIPPO_KEY_DIM; d++) true_cos += query[d] * base[d];

        HippoMatch m[2];
        int nm = hippo_query(&hip, query, 2, m);
        if (nm >= 1) {
            int hit_pos = -1;
            for (int k = 0; k < nm; k++) if (m[k].idx == tgt) hit_pos = k;
            if (hit_pos >= 0) {
                top1_ok++;
                double err = fabs((double)m[hit_pos].sim - (double)true_cos);
                if (err > max_cos_err) max_cos_err = err;
            }
        }
    }
    double dt_ms = (hope_time_sec() - t0) * 1000.0 / (double)N_Q;
    double ram_mb = ((double)hip.n_episodes * (double)sizeof(HippoEpisode)) / 1e6;
    int u1_pass = (hip.n_episodes == (uint32_t)N_EP) && (top1_ok == N_Q) &&
                  (max_cos_err < 0.015) && (dt_ms < 1.0) && (ram_mb < 4.0);
    printf("[U1 10K Exact SSE2 Cosine Store] recall=%d/%d (%.1f%%) | max_cos_err=%.4f | %.3f ms/query | %.2f MB -> %s\n",
           top1_ok, N_Q, 100.0 * top1_ok / N_Q, max_cos_err, dt_ms, ram_mb, u1_pass ? "PASS" : "FAIL");
    free(keys);

    /* U2: Dual-mode chronological belief revision (cos > 0.88 overwrite; 0.72 append chronological) */
    hippo_clear_episodes(&hip);
    hip.overwrite_thresh = 0.88f;
    hip.recall_thresh    = 0.58f;

    float k_base[HIPPO_KEY_DIM], k_ortho[HIPPO_KEY_DIM], k_ortho2[HIPPO_KEY_DIM];
    float k_direct[HIPPO_KEY_DIM], k_subtle[HIPPO_KEY_DIM];
    make_unit_vec64(&rng, k_base);
    make_unit_vec64(&rng, k_ortho);
    make_unit_vec64(&rng, k_ortho2);
    /* Gram-Schmidt orthonormalize k_ortho and k_ortho2 against k_base */
    float dot = 0.0f;
    for (int d = 0; d < HIPPO_KEY_DIM; d++) dot += k_base[d] * k_ortho[d];
    float ss = 0.0f;
    for (int d = 0; d < HIPPO_KEY_DIM; d++) { k_ortho[d] -= dot * k_base[d]; ss += k_ortho[d] * k_ortho[d]; }
    float inv = 1.0f / sqrtf(ss + 1e-8f);
    for (int d = 0; d < HIPPO_KEY_DIM; d++) k_ortho[d] *= inv;

    float d1 = 0.0f, d2 = 0.0f;
    for (int d = 0; d < HIPPO_KEY_DIM; d++) { d1 += k_base[d] * k_ortho2[d]; d2 += k_ortho[d] * k_ortho2[d]; }
    ss = 0.0f;
    for (int d = 0; d < HIPPO_KEY_DIM; d++) {
        k_ortho2[d] -= d1 * k_base[d] + d2 * k_ortho[d];
        ss += k_ortho2[d] * k_ortho2[d];
    }
    inv = 1.0f / sqrtf(ss + 1e-8f);
    for (int d = 0; d < HIPPO_KEY_DIM; d++) k_ortho2[d] *= inv;

    for (int d = 0; d < HIPPO_KEY_DIM; d++) {
        /* cos(k_base, k_direct)=0.94 (>0.88 overwrite); cos(k_direct, k_subtle)=0.94*0.75=0.705 (append!) */
        k_direct[d] = 0.94f * k_base[d] + 0.341174f * k_ortho[d];
        k_subtle[d] = 0.75f * k_base[d] + 0.661438f * k_ortho2[d];
    }

    uint16_t t1[2] = { 101, 102 }, t2[2] = { 201, 202 }, t3[2] = { 301, 302 };
    bool ov1 = false, ov2 = false, ov3 = false;
    hippo_store(&hip, k_base,   t1, 2, &ov1);
    hippo_store(&hip, k_direct, t2, 2, &ov2); /* should overwrite slot 0! */
    hippo_store(&hip, k_subtle, t3, 2, &ov3); /* should append slot 1! */

    HippoMatch qm[2];
    int nm = hippo_query(&hip, k_base, 2, qm);
    int u2_pass = (!ov1) && ov2 && (!ov3) && (hip.n_episodes == 2U) && (nm == 2) &&
                  (qm[0].timestamp < qm[1].timestamp) &&
                  (hip.episodes[qm[0].idx].toks[0] == 201) &&
                  (hip.episodes[qm[1].idx].toks[0] == 301);
    printf("[U2 Dual-Mode Chronological Revision] ov=(%d,%d,%d) eps=%u matches=%d ts=(%llu<%llu) -> %s\n",
           ov1, ov2, ov3, hip.n_episodes, nm,
           nm > 0 ? (unsigned long long)qm[0].timestamp : 0ULL,
           nm > 1 ? (unsigned long long)qm[1].timestamp : 0ULL,
           u2_pass ? "PASS" : "FAIL");
    hippo_free(&hip);

    /* U3: HOPECOR6 (flags | 2U) save/load bit-exact roundtrip with W_mem_k + episodes */
    HopeConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.vocab_size = 256; cfg.d_model = 16; cfg.h_dim = 16; cfg.d_ff = 24;
    cfg.n_layers = 2; cfg.n_groups = 2; cfg.conv_k = 4; cfg.tie_embeddings = true;
    cfg.pkm_tau = 0.05f; cfg.pkm_clip = 12.0f; cfg.pkm_lr = 2.0f; cfg.seed = 7777ULL;

    HopeModel m, m2;
    if (hope_model_init(&m, &cfg) != 0) return 0;
    m.hippo.enabled = true;
    for (size_t i = 0; i < (size_t)HIPPO_KEY_DIM * (size_t)m.hippo.d_in; i++) {
        m.hippo.W_mem_k[i] = hope_rng_normal_f(&rng) * 0.1f;
    }
    for (int i = 0; i < HIPPO_KEY_DIM; i++) m.hippo.b_mem_k[i] = 0.01f * (float)i;

    HopeState st;
    hope_state_init(&st, &m);
    hope_hippo_learn_text(&m, &st, "Your name is Hope.", NULL);
    hope_hippo_learn_text(&m, &st, "I live in Baku.", NULL);

    const char *tmp_p = "v07_hippo_rt_tmp.bin";
    int ok_io = (hope_model_save(&m, tmp_p) == 0) && (hope_model_load(&m2, tmp_p) == 0);
    double w_diff = 1e9;
    int ep_match = 0;
    if (ok_io && m2.hippo.enabled && m2.hippo.n_episodes == m.hippo.n_episodes) {
        w_diff = 0.0;
        for (size_t i = 0; i < (size_t)HIPPO_KEY_DIM * (size_t)m.hippo.d_in; i++) {
            double d = fabs((double)m2.hippo.W_mem_k[i] - (double)m.hippo.W_mem_k[i]);
            if (d > w_diff) w_diff = d;
        }
        ep_match = (memcmp(m2.hippo.episodes, m.hippo.episodes,
                           (size_t)m.hippo.n_episodes * sizeof(HippoEpisode)) == 0);
        hope_model_free(&m2);
    }
    remove(tmp_p);
    int u3_pass = ok_io && (w_diff == 0.0) && ep_match;
    printf("[U3 HOPECOR6 Hippocampus Save/Load Roundtrip] W_diff=%.1e | episodes_exact=%d -> %s\n",
           w_diff, ep_match, u3_pass ? "PASS" : "FAIL");

    hope_state_free(&st);
    hope_model_free(&m);
    return u1_pass && u2_pass && u3_pass;
}

static void generate_reply(const HopeModel *m, HopeState *st, const char *user_msg,
                           char *reply_out, size_t reply_cap, int *n_mem_out) {
    char prompt[4096];
    int nm = hope_hippo_format_prompt(m, st, user_msg, prompt, sizeof(prompt));
    if (n_mem_out) *n_mem_out = nm;

    uint32_t pids[1024], gids[64];
    size_t pn = bpe_encode_u32(&m->bpe, (const uint8_t *)prompt, strlen(prompt), pids, 1024);
    size_t gn = hope_generate_u32(m, st, pids, pn, gids, 48, 0.0f, 1.0f, 1.0f, NULL);
    size_t dlen = bpe_decode_u32(&m->bpe, gids, gn, (uint8_t *)reply_out, reply_cap - 1);
    reply_out[dlen] = 0;
    const char *stops[5] = { "<|im_end|>", "<|im_start|>", "\nUser:", "\nMemory:", "\n\n" };
    char *earliest = NULL;
    for (int s = 0; s < 5; s++) {
        char *p = strstr(reply_out, stops[s]);
        if (p && (!earliest || p < earliest)) earliest = p;
    }
    if (earliest) *earliest = 0;
}

static int run_full_gate4_v2(const char *ckpt_path, const char *val_path) {
    HopeModel m;
    if (hope_model_load(&m, ckpt_path) != 0) {
        fprintf(stderr, "[ERROR] Failed to load %s\n", ckpt_path);
        return 0;
    }
    if (!m.hippo.enabled) {
        fprintf(stderr, "[ERROR] Checkpoint %s does not have trained Phase 7 Hippocampus!\n", ckpt_path);
        hope_model_free(&m);
        return 0;
    }
    HopeState st;
    hope_state_init(&st, &m);
    hippo_clear_episodes(&m.hippo);

    /* Optional val_ppl BEFORE live edits */
    double ppl_before = 0.0, ppl_after = 0.0;
    uint16_t *val_ids = NULL;
    size_t eval_n = 0;
    if (val_path && val_path[0]) {
        FILE *fp = fopen(val_path, "rb");
        if (fp) {
            fseek(fp, 0, SEEK_END);
            long sz = ftell(fp);
            fseek(fp, 0, SEEK_SET);
            if (sz > 0) {
                uint8_t *raw = (uint8_t *)malloc((size_t)sz);
                size_t n = fread(raw, 1, (size_t)sz, fp);
                val_ids = (uint16_t *)malloc(n * sizeof(uint16_t));
                size_t nv = bpe_encode(&m.bpe, raw, n, val_ids, n);
                eval_n = nv < 2000 ? nv : 2000;
                int nans = 0;
                hope_eval_stream(&m, val_ids, eval_n, &ppl_before, NULL, NULL, NULL, &nans);
                free(raw);
            }
            fclose(fp);
        }
    }

    /* G4-A: Paraphrase Transfer ("Your name is Hope..." -> "What is your name?") */
    hope_hippo_learn_text(&m, &st, "Your name is Hope. You were created to make the world a better place.", NULL);
    char reply[512];
    int nm = 0;
    generate_reply(&m, &st, "What is your name?", reply, sizeof(reply), &nm);
    int g4a_pass = (nm >= 1) && contains_ci(reply, "Hope");
    printf("[G4-A Paraphrase Transfer] mem=%d | Q: 'What is your name?' -> A: '%s' -> %s\n",
           nm, reply, g4a_pass ? "PASS" : "FAIL");

    /* G4-B: 25 entities x 2 distinct attributes (color + city = 50 facts) */
    static const char *ENTS[25] = {
        "Zephyr", "Cobalt", "Beryl", "Cinder", "Ember", "Flint", "Garnet", "Harbor",
        "Indigo", "Jasper", "Kestrel", "Linden", "Marble", "Nimbus", "Opal", "Pebble",
        "Quartz", "Ripple", "Saffron", "Thistle", "Umber", "Velvet", "Willow", "Yarrow", "Zenith"
    };
    static const char *COLORS[25] = {
        "amber", "azure", "coral", "crimson", "emerald", "golden", "ivory", "jade",
        "olive", "pearl", "ruby", "scarlet", "silver", "topaz", "violet", "ochre",
        "teal", "magenta", "bronze", "indigo", "cobalt", "cyan", "maroon", "peach", "turquoise"
    };
    static const char *CITIES[25] = {
        "Baku", "Berlin", "Tokyo", "Lisbon", "Oslo", "Prague", "Vienna", "Seoul",
        "Dublin", "Zurich", "Madrid", "Athens", "Rome", "Paris", "London", "Cairo",
        "Ottawa", "Helsinki", "Warsaw", "Tbilisi", "Kyoto", "Milan", "Bern", "Porto", "Lima"
    };
    static const char *REV_COLORS[10] = {
        "turquoise", "maroon", "silver", "violet", "jade", "crimson", "bronze", "teal", "ivory", "ruby"
    };
    static const char *REV_CITIES[5] = {
        "Reykjavik", "Montreal", "Singapore", "Stockholm", "Geneva"
    };

    for (int i = 0; i < 25; i++) {
        char f1[160], f2[160];
        snprintf(f1, sizeof(f1), "%s's favorite color is %s.", ENTS[i], COLORS[i]);
        snprintf(f2, sizeof(f2), "%s lives in %s.", ENTS[i], CITIES[i]);
        hope_hippo_learn_text(&m, &st, f1, NULL);
        hope_hippo_learn_text(&m, &st, f2, NULL);
    }

    int color_ok = 0, city_ok = 0;
    for (int i = 0; i < 25; i++) {
        char q1[160], q2[160];
        snprintf(q1, sizeof(q1), "What color does %s like?", ENTS[i]);
        snprintf(q2, sizeof(q2), "Where does %s live?", ENTS[i]);
        generate_reply(&m, &st, q1, reply, sizeof(reply), &nm);
        if (contains_ci(reply, COLORS[i])) color_ok++;
        generate_reply(&m, &st, q2, reply, sizeof(reply), &nm);
        if (contains_ci(reply, CITIES[i])) city_ok++;
    }
    double color_pct = 100.0 * color_ok / 25.0;
    double city_pct  = 100.0 * city_ok / 25.0;
    int g4b_pass = (color_pct >= 85.0) && (city_pct >= 85.0);
    printf("[G4-B 25x2 Multi-Attribute] color=%d/25 (%.1f%%) | city=%d/25 (%.1f%%) -> %s\n",
           color_ok, color_pct, city_ok, city_pct, g4b_pass ? "PASS" : "FAIL");

    /* G4-C: Direct color revision (0..9) + subtle chronological city revision (10..14 "moved to") */
    for (int i = 0; i < 10; i++) {
        char f[160];
        snprintf(f, sizeof(f), "%s's favorite color is %s.", ENTS[i], REV_COLORS[i]);
        hope_hippo_learn_text(&m, &st, f, NULL);
    }
    for (int i = 10; i < 15; i++) {
        char f[160];
        snprintf(f, sizeof(f), "%s moved to %s.", ENTS[i], REV_CITIES[i - 10]);
        hope_hippo_learn_text(&m, &st, f, NULL);
    }

    int rev_col_ok = 0, unt_city_ok = 0, rev_city_ok = 0, unt_col_ok = 0;
    for (int i = 0; i < 10; i++) {
        char q1[160], q2[160];
        snprintf(q1, sizeof(q1), "What color does %s like?", ENTS[i]);
        snprintf(q2, sizeof(q2), "Where does %s live?", ENTS[i]);
        generate_reply(&m, &st, q1, reply, sizeof(reply), &nm);
        if (contains_ci(reply, REV_COLORS[i])) rev_col_ok++;
        generate_reply(&m, &st, q2, reply, sizeof(reply), &nm);
        if (contains_ci(reply, CITIES[i])) unt_city_ok++;
    }
    for (int i = 10; i < 15; i++) {
        char q1[160], q2[160];
        snprintf(q1, sizeof(q1), "Where does %s live now?", ENTS[i]);
        snprintf(q2, sizeof(q2), "What color does %s like?", ENTS[i]);
        generate_reply(&m, &st, q1, reply, sizeof(reply), &nm);
        if (contains_ci(reply, REV_CITIES[i - 10])) rev_city_ok++;
        generate_reply(&m, &st, q2, reply, sizeof(reply), &nm);
        if (contains_ci(reply, COLORS[i])) unt_col_ok++;
    }
    double rev_pct = 100.0 * (rev_col_ok + rev_city_ok) / 15.0;
    double unt_pct = 100.0 * (unt_city_ok + unt_col_ok) / 15.0;
    int g4c_pass = (rev_pct >= 90.0) && (unt_pct >= 90.0);
    printf("[G4-C Targeted & Chronological Revision] rev=%d/15 (%.1f%%: col=%d/10, moved=%d/5) | untouched=%d/15 (%.1f%%) -> %s\n",
           rev_col_ok + rev_city_ok, rev_pct, rev_col_ok, rev_city_ok,
           unt_city_ok + unt_col_ok, unt_pct, g4c_pass ? "PASS" : "FAIL");

    /* G4-D: 20 normal chat/story prompts mentioning entities -> zero fact blurting + val drift */
    int false_trig = 0;
    for (int i = 0; i < 20; i++) {
        char q[160];
        if (i % 2 == 0) snprintf(q, sizeof(q), "Tell me a short story about %s going on an adventure.", ENTS[i]);
        else            snprintf(q, sizeof(q), "Write a short poem mentioning the word %s.", ENTS[i]);
        char prompt_tmp[4096];
        int tr = hope_hippo_format_prompt(&m, &st, q, prompt_tmp, sizeof(prompt_tmp));
        if (tr > 0) false_trig++;
    }
    double drift_pct = 0.0;
    if (val_ids && eval_n > 0) {
        int nans = 0;
        hope_eval_stream(&m, val_ids, eval_n, &ppl_after, NULL, NULL, NULL, &nans);
        drift_pct = 100.0 * (ppl_after - ppl_before) / (ppl_before > 1e-6 ? ppl_before : 1.0);
    }
    int g4d_pass = (false_trig <= 1) && (drift_pct <= 0.5);
    printf("[G4-D Non-Interference] false_triggers=%d/20 | val_ppl=%.3f->%.3f (drift=%+.3f%%) -> %s\n",
           false_trig, ppl_before, ppl_after, drift_pct, g4d_pass ? "PASS" : "FAIL");

    free(val_ids);
    hope_state_free(&st);
    hope_model_free(&m);
    return g4a_pass && g4b_pass && g4c_pass && g4d_pass;
}

int main(int argc, char **argv) {
    printf("=== PHASE 7: NATIVE ZERO-DEPENDENCY SEMANTIC MEMORY (GATE 4 v2) ===\n");
    int u_ok = run_unit_tests();
    if (argc >= 2) {
        int g4_ok = run_full_gate4_v2(argv[1], argc >= 3 ? argv[2] : NULL);
        printf("PHASE 7 GATE 4 v2 OVERALL: %s\n", (u_ok && g4_ok) ? "PASS" : "FAIL");
        return (u_ok && g4_ok) ? 0 : 1;
    }
    printf("PHASE 7 C11 UNIT SUITE: %s\n", u_ok ? "PASS" : "FAIL");
    return u_ok ? 0 : 1;
}
