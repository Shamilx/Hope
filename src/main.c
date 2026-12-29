#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "hope/common.h"
#include "hope/model.h"

static uint8_t *read_entire_file(const char *path, size_t *len_out) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    if (sz < 0) { fclose(fp); return NULL; }
    fseek(fp, 0, SEEK_SET);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz + 1U);
    if (!buf) { fclose(fp); return NULL; }
    size_t rd = fread(buf, 1, (size_t)sz, fp);
    buf[rd] = 0;
    fclose(fp);
    *len_out = rd;
    return buf;
}

static size_t count_duplicate_lines(const uint8_t *a, size_t alen, const uint8_t *b, size_t blen) {
    size_t dups = 0;
    size_t i = 0;
    while (i < blen) {
        size_t s = i;
        while (i < blen && b[i] != '\n') i++;
        size_t llen = i - s;
        if (i < blen && b[i] == '\n') i++;
        if (llen == 0) continue;

        size_t j = 0;
        while (j < alen) {
            size_t ts = j;
            while (j < alen && a[j] != '\n') j++;
            size_t tlen = j - ts;
            if (j < alen && a[j] == '\n') j++;
            if (tlen == llen && memcmp(a + ts, b + s, llen) == 0) {
                dups++;
                break;
            }
        }
    }
    return dups;
}

static void print_escaped(const uint8_t *buf, size_t len) {
    for (size_t i = 0; i < len; i++) {
        uint8_t c = buf[i];
        if (c == '\n') printf("\\n");
        else if (c == '\r') printf("\\r");
        else if (c == '\t') printf("\\t");
        else if (c >= 32 && c < 127) putchar((int)c);
        else printf("\\x%02x", c);
    }
}

/* Interactive --chat CLI: direct natural chat (no !ask needed), live token streaming,
 * O(1) persistent multi-turn state (!reset to clear), live !learn <text>, optional --q8 */
typedef struct {
    int   id;
    float p;
} ChatProbIdx;

static int cmp_chat_prob_desc(const void *a, const void *b) {
    float pa = ((const ChatProbIdx *)a)->p;
    float pb = ((const ChatProbIdx *)b)->p;
    return (pb > pa) - (pb < pa);
}

static uint32_t chat_sample_next(const HopeModel *m, HopeState *st,
                                 const uint32_t *recent, int recent_n,
                                 float temp, float top_p, float rep_pen,
                                 ChatProbIdx *sorted, HopeRng *rng) {
    const int V = m->cfg.vocab_size;
    float *scaled = st->tmp_v1;
    float *probs  = st->tmp_v2;
    memcpy(scaled, st->y_total, (size_t)V * sizeof(float));

    if (rep_pen > 1.001f && recent_n > 0) {
        for (int r = 0; r < recent_n; r++) {
            uint32_t rt = recent[r];
            int dup = 0;
            for (int prev = 0; prev < r; prev++) {
                if (recent[prev] == rt) { dup = 1; break; }
            }
            if (!dup && rt < (uint32_t)V) {
                if (scaled[rt] > 0.0f) scaled[rt] /= rep_pen;
                else                   scaled[rt] *= rep_pen;
            }
        }
    }

    if (temp <= 1e-3f || !rng) {
        int best = 0;
        for (int v = 1; v < V; v++) if (scaled[v] > scaled[best]) best = v;
        return (uint32_t)best;
    }

    float inv_t = 1.0f / temp;
    for (int v = 0; v < V; v++) scaled[v] *= inv_t;
    hope_softmax_f(scaled, probs, V);

    if (sorted && top_p > 0.0f && top_p < 0.999f) {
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
            return (uint32_t)best;
        }
        qsort(sorted, (size_t)ns, sizeof(ChatProbIdx), cmp_chat_prob_desc);
        float cum = 0.0f;
        int cut = ns;
        for (int v = 0; v < ns; v++) {
            cum += sorted[v].p;
            if (cum >= top_p) { cut = v + 1; break; }
        }
        float u = hope_rng_uniform_f(rng) * cum;
        float cdf = 0.0f;
        for (int v = 0; v < cut; v++) {
            cdf += sorted[v].p;
            if (u <= cdf) return (uint32_t)sorted[v].id;
        }
        return (uint32_t)sorted[0].id;
    }

    float u = hope_rng_uniform_f(rng);
    float cdf = 0.0f;
    for (int v = 0; v < V; v++) {
        cdf += probs[v];
        if (u <= cdf) return (uint32_t)v;
    }
    return (uint32_t)(V - 1);
}

static long file_size_bytes(const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1L;
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fclose(fp);
    return sz;
}

static int run_quant_q4_mode(const char *in_path, const char *out_path) {
    long in_sz = file_size_bytes(in_path);
    if (in_sz <= 0) {
        fprintf(stderr, "[quant-q4] Could not open '%s'.\n", in_path);
        return 1;
    }
    double t0 = hope_time_sec();
    HopeModel m;
    if (hope_model_load(&m, in_path) != 0) {
        fprintf(stderr, "[quant-q4] Failed to load checkpoint '%s'.\n", in_path);
        return 1;
    }
    const char *src_fmt = m.has_q4 ? "Q4_0" : (m.has_q8 ? "Q8_0" : "FP32");
    if (hope_model_quantize_q4(&m) != 0) {
        fprintf(stderr, "[quant-q4] Q4_0 quantization failed.\n");
        hope_model_free(&m);
        return 1;
    }
    if (hope_model_save(&m, out_path) != 0) {
        fprintf(stderr, "[quant-q4] Failed to save '%s'.\n", out_path);
        hope_model_free(&m);
        return 1;
    }
    size_t n_params = hope_model_core_params(&m);
    hope_model_free(&m);
    long out_sz = file_size_bytes(out_path);
    double dt = hope_time_sec() - t0;
    double ratio = (out_sz > 0) ? ((double)in_sz / (double)out_sz) : 0.0;
    printf("[quant-q4] %s (%s, %.2f MB) -> %s (Q4_0, %.2f MB) | %.2fx smaller | Core=%zu params | %.2fs\n",
           in_path, src_fmt, (double)in_sz / 1e6,
           out_path, (double)out_sz / 1e6, ratio, n_params, dt);
    return 0;
}

static int run_bench_mode(const char *ckpt_path) {
    long fsz = file_size_bytes(ckpt_path);
    if (fsz <= 0) {
        fprintf(stderr, "[bench] Could not open '%s'.\n", ckpt_path);
        return 1;
    }
    double t_load0 = hope_time_sec();
    HopeModel m;
    if (hope_model_load(&m, ckpt_path) != 0) {
        fprintf(stderr, "[bench] Failed to load '%s'.\n", ckpt_path);
        return 1;
    }
    double load_sec = hope_time_sec() - t_load0;

    HopeState st;
    if (hope_state_init(&st, &m) != 0) {
        fprintf(stderr, "[bench] State init failed.\n");
        hope_model_free(&m);
        return 1;
    }
    hope_state_reset(&st);

    const char *arch = m.cfg.is_delta ? (m.cfg.swa_every > 0 ? "Hybrid-SWA" : "Delta") : "RTRL";
    const char *qfmt = m.has_q4 ? "Q4_0" : (m.has_q8 ? "Q8_0" : "FP32");
    int n_threads = 1;
#ifdef _OPENMP
    n_threads = omp_get_max_threads();
#endif

    uint32_t prompt_ids[64];
    const char *seed_text = "User: Write a Python function to reverse a list.\nAssistant:";
    size_t pn = bpe_encode_u32(&m.bpe, (const uint8_t *)seed_text, strlen(seed_text), prompt_ids, 64);
    if (pn == 0) { prompt_ids[0] = 1; pn = 1; }

    /* Warmup 16 steps */
    for (int w = 0; w < 16; w++) {
        hope_forward_step(&m, &st, prompt_ids[(size_t)w % pn], false);
    }

    const int N_STEPS = 200;
    const int V = m.cfg.vocab_size;
    double chk = 0.0;
    uint32_t cur_tok = prompt_ids[pn - 1];
    double t0 = hope_time_sec();
    for (int s = 0; s < N_STEPS; s++) {
        hope_forward_step(&m, &st, cur_tok, false);
        int best = 0;
        for (int v = 1; v < V; v++) {
            if (st.y_total[v] > st.y_total[best]) best = v;
        }
        cur_tok = (uint32_t)best;
        chk += (double)st.y_total[best];
    }
    double dt = hope_time_sec() - t0;
    double tps = (double)N_STEPS / (dt > 1e-9 ? dt : 1e-9);
    double ms_tok = 1000.0 / (tps > 1e-9 ? tps : 1e-9);
    double rss_mb = hope_peak_rss_mb();

    printf("[bench] %s | %s/%s | L=%d D=%d V=%d | Core=%zu | File=%.2f MB | Load=%.3fs | RSS=%.2f MB | OMP=%dT\n",
           ckpt_path, arch, qfmt, m.n_layers, m.cfg.d_model, m.cfg.vocab_size,
           hope_model_core_params(&m), (double)fsz / 1e6, load_sec, rss_mb, n_threads);
    printf("[bench] %d decode steps in %.3fs -> %.2f tok/s (%.2f ms/tok, chk=%.2f)\n",
           N_STEPS, dt, tps, ms_tok, chk);

    hope_state_free(&st);
    hope_model_free(&m);
    return 0;
}

static int run_chat_mode(const char *ckpt_path, bool use_q8, bool use_q4) {
    HopeModel m;
    if (hope_model_load(&m, ckpt_path) != 0) {
        fprintf(stderr, "[chat] Could not load checkpoint '%s'. Train first with hope.\n", ckpt_path);
        return 1;
    }
    if (use_q4 && !m.has_q4) {
        if (hope_model_quantize_q4(&m) != 0) {
            fprintf(stderr, "[chat] Q4_0 quantization failed.\n");
            hope_model_free(&m);
            return 1;
        }
    } else if (use_q8 && !m.has_q8 && !m.has_q4) {
        if (hope_model_quantize_q8(&m) != 0) {
            fprintf(stderr, "[chat] Q8_0 quantization failed.\n");
            hope_model_free(&m);
            return 1;
        }
    }

    HopeState st, aux_st;
    HopeGrad  g;
    HopeOpt   opt;
    memset(&g, 0, sizeof(g));
    memset(&opt, 0, sizeof(opt));
    hope_state_init(&st, &m);
    hope_state_init(&aux_st, &m);
    hope_state_reset(&st);
    if (!m.has_q8 && !m.has_q4 && !m.cfg.is_delta) {
        hope_grad_init(&g, &m);
        hope_opt_init(&opt, &m);
    }
    ChatProbIdx *sorted = (ChatProbIdx *)malloc((size_t)m.cfg.vocab_size * sizeof(ChatProbIdx));
    HopeRng rng;
    hope_rng_seed(&rng, 424242ULL);

    printf("Hope loaded (%s, %s/%s, L=%d, D=%d, V=%d, Core=%zu params, Hippo=%s, RAM=%.1f MB).\n"
           "Just type naturally to chat! Commands: !learn <fact>, !raw <text>, !reset, !temp <f>, !save, !quit\n",
           ckpt_path, m.cfg.is_delta ? (m.cfg.swa_every > 0 ? "Hybrid-SWA" : "Delta") : "RTRL",
           m.has_q4 ? "Q4_0" : (m.has_q8 ? "Q8_0" : "FP32"),
           m.n_layers, m.cfg.d_model, m.bpe.vocab_size,
           hope_model_core_params(&m),
           m.hippo.enabled ? (m.hippo.has_write_gate ? "AUTO" : "ON") : "OFF",
           hope_peak_rss_mb());

    char line[1024], fmt_buf[4096], learn_buf[1024], reply_acc[16384];
    uint32_t ids[4096], recent[64];
    uint8_t tok_dec[256];
    int recent_n = 0;
    int turn_count = 0;
    float chat_temp = m.bpe.is_qwen2_pre ? 0.60f : 0.35f;
    float chat_topp = m.bpe.is_qwen2_pre ? 0.95f : 0.90f;
    float chat_rep  = m.bpe.is_qwen2_pre ? 1.05f : 1.15f;

    while (1) {
        printf("\nYou: ");
        fflush(stdout);
        if (!fgets(line, sizeof(line), stdin)) break;
        size_t len = strlen(line);
        while (len > 0 && (line[len - 1] == '\r')) line[--len] = 0;

        if (strncmp(line, "!quit", 5) == 0 || strncmp(line, "!exit", 5) == 0) break;
        if (strncmp(line, "!reset", 6) == 0) {
            hope_state_reset(&st);
            recent_n = 0;
            turn_count = 0;
            printf("[conversation context reset; long-term memory kept]\n");
            continue;
        }
        if (strncmp(line, "!save", 5) == 0) {
            printf(hope_model_save(&m, ckpt_path) == 0 ? "[saved %s]\n" : "[save failed]\n", ckpt_path);
            continue;
        }
        if (strncmp(line, "!temp ", 6) == 0) {
            chat_temp = (float)atof(line + 6);
            if (chat_temp < 0.0f) chat_temp = 0.0f;
            printf("[temperature=%.2f]\n", chat_temp);
            continue;
        }
        if (strncmp(line, "!topp ", 6) == 0) {
            chat_topp = (float)atof(line + 6);
            if (chat_topp < 0.05f) chat_topp = 0.05f;
            if (chat_topp > 1.0f)  chat_topp = 1.0f;
            printf("[top_p=%.2f]\n", chat_topp);
            continue;
        }
        if (strncmp(line, "!rep ", 5) == 0) {
            chat_rep = (float)atof(line + 5);
            if (chat_rep < 1.0f) chat_rep = 1.0f;
            printf("[rep_penalty=%.2f]\n", chat_rep);
            continue;
        }
        if (strncmp(line, "!learn ", 7) == 0) {
            const char *src = line + 7;
            size_t out_i = 0;
            for (size_t i = 0; src[i] && out_i + 1 < sizeof(learn_buf); i++) {
                if (src[i] == '\\' && src[i + 1] == 'n') {
                    learn_buf[out_i++] = '\n';
                    i++;
                } else {
                    learn_buf[out_i++] = src[i];
                }
            }
            learn_buf[out_i] = 0;
            char hippo_buf[1024];
            memcpy(hippo_buf, learn_buf, out_i + 1);
            size_t hlen = out_i;
            while (hlen > 0 && (hippo_buf[hlen - 1] == '\n' || hippo_buf[hlen - 1] == '\r')) {
                hippo_buf[--hlen] = 0;
            }
            size_t n = bpe_encode_u32(&m.bpe, (const uint8_t *)learn_buf, out_i, ids, 4096);
            if (m.cfg.is_delta && m.hippo.enabled) {
                /* Delta-Rule/Hybrid + Hippocampus: write to Hippocampus ONLY */
                bool ovw = false;
                hope_hippo_learn_text(&m, &aux_st, hippo_buf, &ovw);
                printf("[learned %zu BPE toks live | Hippo=%u eps (%s) | RAM=%.1f MB]\n",
                       n, m.hippo.n_episodes, ovw ? "revised" : "stored", hope_peak_rss_mb());
            } else {
                uint16_t ids16[2048];
                size_t n16 = n < 2048 ? n : 2048;
                for (size_t k = 0; k < n16; k++) ids16[k] = (uint16_t)ids[k];
                for (int r = 0; r < 5; r++) {
                    bool core_frozen = (m.has_q8 || m.has_q4 || m.cfg.is_delta);
                    hope_live_learn_stream(&m, &aux_st, core_frozen ? NULL : &g, core_frozen ? NULL : &opt,
                                           ids16, n16, core_frozen ? 0.0f : 0.0002f);
                }
                if (m.hippo.enabled) {
                    bool ovw = false;
                    hope_hippo_learn_text(&m, &aux_st, hippo_buf, &ovw);
                    printf("[learned %zu BPE toks live | PKM=%u rows | Hippo=%u eps (%s) | RAM=%.1f MB]\n",
                           n, m.pkm.n_rows, m.hippo.n_episodes, ovw ? "revised" : "stored", hope_peak_rss_mb());
                } else {
                    printf("[learned %zu BPE toks x5 live | PKM=%u rows | RAM=%.1f MB]\n",
                           n, m.pkm.n_rows, hope_peak_rss_mb());
                }
            }
            continue;
        }

        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = 0;
        if (len == 0) continue;

        /* Raw continuation mode via !raw <text>; everything else is direct natural chat! */
        bool is_raw = (strncmp(line, "!raw ", 5) == 0);
        const char *msg = line;
        if (is_raw) msg = line + 5;
        else if (strncmp(line, "!ask ", 5) == 0) msg = line + 5;

        int n_mem = 0;
        const char *feed_str = msg;
        if (is_raw) {
            hope_state_reset(&st);
            recent_n = 0;
            turn_count = 0;
        } else {
            /* Preserve ongoing multi-turn state &st; only reset on turn 0! */
            if (turn_count == 0) {
                hope_state_reset(&st);
                recent_n = 0;
            }
            n_mem = hope_hippo_format_prompt_ex(&m, &aux_st, msg, turn_count > 0, fmt_buf, sizeof(fmt_buf));
            feed_str = fmt_buf;
        }

        size_t plen = bpe_encode_u32(&m.bpe, (const uint8_t *)feed_str, strlen(feed_str), ids, 4096);
        double t0 = hope_time_sec();
        recent_n = 0; /* Only penalize generated tokens, never prompt/Memory tokens! */
        for (size_t i = 0; i < plen; i++) {
            hope_forward_step(&m, &st, ids[i], false);
        }

        printf(is_raw ? "%s" : (m.bpe.is_gpt2_bpe ? "Hope: " : "Hope:"), is_raw ? msg : "");
        fflush(stdout);

        size_t max_new = is_raw ? 120 : (m.bpe.is_qwen2_pre ? 1024 : 256);
        size_t gen_n = 0;
        size_t acc_len = 0;
        reply_acc[0] = 0;
        size_t printed_len = 0;

        for (size_t t = 0; t < max_new; t++) {
            uint32_t nt = chat_sample_next(&m, &st, recent, recent_n,
                                           chat_temp, chat_topp, chat_rep, sorted, &rng);
            if (!is_raw && m.bpe.is_gpt2_bpe && nt == m.bpe.eos_id) {
                break;
            }
            gen_n++;
            if (recent_n < 64) recent[recent_n++] = nt;
            else { memmove(recent, recent + 1, 63 * sizeof(uint32_t)); recent[63] = nt; }

            size_t dlen = bpe_decode_u32(&m.bpe, &nt, 1, tok_dec, sizeof(tok_dec) - 1);
            tok_dec[dlen] = 0;
            if (acc_len + dlen + 1 < sizeof(reply_acc)) {
                memcpy(reply_acc + acc_len, tok_dec, dlen);
                acc_len += dlen;
                reply_acc[acc_len] = 0;
            }

            if (!is_raw && !m.bpe.is_gpt2_bpe) {
                const char *s1 = strstr(reply_acc, "\nUser:");
                const char *s2 = strstr(reply_acc, "\nMemory:");
                const char *stop = s1;
                if (s2 && (!stop || s2 < stop)) stop = s2;
                if (stop) {
                    size_t cut = (size_t)(stop - reply_acc);
                    if (cut > printed_len) {
                        fwrite(reply_acc + printed_len, 1, cut - printed_len, stdout);
                        fflush(stdout);
                        printed_len = cut;
                    }
                    break;
                }
                /* Hold back last 8 chars while streaming so "\nUser:" / "\nMemory:" never flashes */
                if (acc_len > printed_len + 8) {
                    size_t safe = acc_len - 8;
                    fwrite(reply_acc + printed_len, 1, safe - printed_len, stdout);
                    fflush(stdout);
                    printed_len = safe;
                }
            } else {
                fwrite(tok_dec, 1, dlen, stdout);
                fflush(stdout);
                printed_len = acc_len;
            }
            hope_forward_step(&m, &st, nt, false);
        }
        if (!is_raw && !m.bpe.is_gpt2_bpe && acc_len > printed_len) {
            const char *s1 = strstr(reply_acc, "\nUser:");
            const char *s2 = strstr(reply_acc, "\nMemory:");
            const char *stop = s1;
            if (s2 && (!stop || s2 < stop)) stop = s2;
            size_t end = stop ? (size_t)(stop - reply_acc) : acc_len;
            if (end > printed_len) fwrite(reply_acc + printed_len, 1, end - printed_len, stdout);
        }
        /* Auto-capture persistent facts into long-term Hippocampus (without needing !learn!) */
        int auto_saved = 0;
        if (!is_raw && m.hippo.enabled && m.hippo.has_write_gate) {
            bool auto_ov = false;
            float auto_p = 0.0f;
            if (hope_hippo_maybe_auto_learn(&m, &aux_st, msg, &auto_ov, &auto_p) >= 0) {
                auto_saved = auto_ov ? 2 : 1;
            }
        }
        double dt = hope_time_sec() - t0;
        if (auto_saved > 0) {
            printf("\n[%.1f tok/s | mem=%d | auto-%s (Hippo=%u) | %.1f MB RAM]\n",
                   (double)gen_n / (dt > 1e-6 ? dt : 1e-6), n_mem,
                   auto_saved == 2 ? "revised" : "saved", m.hippo.n_episodes, hope_peak_rss_mb());
        } else {
            printf("\n[%.1f tok/s | mem=%d | %.1f MB RAM]\n",
                   (double)gen_n / (dt > 1e-6 ? dt : 1e-6), n_mem, hope_peak_rss_mb());
        }
        if (!is_raw) turn_count++;
    }

    free(sorted);
    if (!m.has_q8 && !m.has_q4 && !m.cfg.is_delta) {
        hope_opt_free(&opt);
        hope_grad_free(&g);
    }
    hope_state_free(&aux_st);
    hope_state_free(&st);
    hope_model_free(&m);
    return 0;
}

int main(int argc, char **argv) {
    const char *ckpt_path = "hope.bin";
    if (argc > 1 && strcmp(argv[1], "--quant-q4") == 0) {
        if (argc < 4) {
            fprintf(stderr, "Usage: %s --quant-q4 <in.bin> <out_q4.bin>\n", argv[0]);
            return 1;
        }
        return run_quant_q4_mode(argv[2], argv[3]);
    }
    if (argc > 1 && strcmp(argv[1], "--bench") == 0) {
        if (argc < 3) {
            fprintf(stderr, "Usage: %s --bench <ckpt.bin>\n", argv[0]);
            return 1;
        }
        return run_bench_mode(argv[2]);
    }
    if (argc > 1 && strcmp(argv[1], "--chat") == 0) {
        bool use_q8 = false;
        bool use_q4 = false;
        const char *path = ckpt_path;
        for (int a = 2; a < argc; a++) {
            if (strcmp(argv[a], "--q8") == 0) use_q8 = true;
            else if (strcmp(argv[a], "--q4") == 0) use_q4 = true;
            else path = argv[a];
        }
        return run_chat_mode(path, use_q8, use_q4);
    }

    double t_all = hope_time_sec();
    printf("=== GATE 3: UNIFIED HOPE ENGINE (L=2 RTRL + BPE + 65K PKM) ===\n");
    fflush(stdout);

    /* 1. Load train.txt and val.txt and verify 0 duplicate lines */
    size_t train_bytes = 0, val_bytes = 0;
    uint8_t *train_raw = read_entire_file("data/train.txt", &train_bytes);
    uint8_t *val_raw   = read_entire_file("data/val.txt", &val_bytes);
    if (!train_raw || !val_raw) {
        fprintf(stderr, "[ERROR] Missing data/train.txt or data/val.txt. Run python scripts/gen_corpus.py first.\n");
        free(train_raw); free(val_raw);
        return 1;
    }
    size_t dup_lines = count_duplicate_lines(train_raw, train_bytes, val_raw, val_bytes);

    /* 2. Train pure C11 Byte-Level BPE strictly on train.txt */
    HopeConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.vocab_size    = BPE_VOCAB_SIZE; /* 384 */
    cfg.d_model       = 64;
    cfg.h_dim         = 128;
    cfg.d_ff          = 192;
    cfg.n_layers      = 2;
    cfg.n_groups      = 1;
    cfg.pkm_tau       = 0.05f;
    cfg.pkm_clip      = 12.0f;
    cfg.pkm_lr        = 2.2f;           /* Unified NLMS PKM lr (<4.0 contraction-stable, fast 5-shot edits) */
    cfg.pkm_active_wd = 8e-3f;          /* Active-slot-only decay (ZERO decay on inactive slots) */
    cfg.seed          = 20260301ULL;

    HopeModel model;
    if (hope_model_init(&model, &cfg) != 0) {
        fprintf(stderr, "[ERROR] hope_model_init failed.\n");
        return 1;
    }

    double t_bpe0 = hope_time_sec();
    bpe_train(&model.bpe, train_raw, train_bytes, BPE_VOCAB_SIZE);
    uint16_t *train_ids = (uint16_t *)malloc(train_bytes * sizeof(uint16_t));
    uint16_t *val_ids   = (uint16_t *)malloc(val_bytes   * sizeof(uint16_t));
    size_t n_train = bpe_encode(&model.bpe, train_raw, train_bytes, train_ids, train_bytes);
    size_t n_val   = bpe_encode(&model.bpe, val_raw,   val_bytes,   val_ids,   val_bytes);
    double chars_per_tok = (double)train_bytes / (double)(n_train > 0 ? n_train : 1);

    /* Verify exact BPE roundtrip */
    {
        uint8_t dec_chk[4096];
        size_t test_len = val_bytes < 2048 ? val_bytes : 2048;
        uint16_t tmp_ids[2048];
        size_t tn = bpe_encode(&model.bpe, val_raw, test_len, tmp_ids, 2048);
        size_t dn = bpe_decode(&model.bpe, tmp_ids, tn, dec_chk, sizeof(dec_chk));
        if (dn != test_len || memcmp(dec_chk, val_raw, test_len) != 0) {
            fprintf(stderr, "[ERROR] BPE roundtrip mismatch!\n");
            return 1;
        }
    }

    printf("Corpus: train_bytes=%zu (%zu toks) | val_bytes=%zu (%zu toks) | duplicate_lines=%zu | BPE V=%d | chars/tok=%.3f (%.2fs)\n",
           train_bytes, n_train, val_bytes, n_val, dup_lines, model.bpe.vocab_size,
           chars_per_tok, hope_time_sec() - t_bpe0);
    fflush(stdout);

    /* 3. Pretraining with OpenMP parallel batches (batch=16, chunk=64, <=15 epochs / <=160s) */
    const int BATCH = 16;
    const int CHUNK = 64;
    const int MAX_EPOCHS = 15;
    const double TIME_BUDGET_SEC = 150.0;
    const float LR_MAX = 0.005f, LR_MIN = 0.0005f;

    HopeState b_st[16];
    HopeGrad  b_gr[16];
    HopeGrad  tot_gr;
    HopeOpt   opt;
    hope_grad_init(&tot_gr, &model);
    hope_opt_init(&opt, &model);
    for (int b = 0; b < BATCH; b++) {
        hope_state_init(&b_st[b], &model);
        hope_grad_init(&b_gr[b], &model);
    }

    size_t n_chunks = (n_train > (size_t)(CHUNK + 1)) ? ((n_train - 1) / (size_t)CHUNK) : 0;
    size_t *chunk_order = (size_t *)malloc(n_chunks * sizeof(size_t));
    for (size_t i = 0; i < n_chunks; i++) chunk_order[i] = i;

    size_t steps_per_epoch = n_chunks / (size_t)BATCH;
    size_t total_steps_est = steps_per_epoch * (size_t)MAX_EPOCHS;
    size_t global_step = 0;
    size_t total_train_toks = 0;
    int train_nans = 0;
    int epochs_done = 0;

    HopeRng shuf_rng;
    hope_rng_seed(&shuf_rng, 20260302ULL);
    double t_tr0 = hope_time_sec();

    for (int ep = 1; ep <= MAX_EPOCHS; ep++) {
        for (size_t i = n_chunks - 1; i > 0; i--) {
            size_t j = (size_t)(hope_rng_next_u64(&shuf_rng) % (uint64_t)(i + 1));
            size_t tmp = chunk_order[i]; chunk_order[i] = chunk_order[j]; chunk_order[j] = tmp;
        }

        double ep_loss = 0.0;
        size_t ep_toks = 0;

        for (size_t sb = 0; sb < steps_per_epoch; sb++) {
            float prog = (total_steps_est > 1) ? ((float)global_step / (float)(total_steps_est - 1)) : 1.0f;
            if (prog > 1.0f) prog = 1.0f;
            float lr_now = LR_MIN + 0.5f * (LR_MAX - LR_MIN) * (1.0f + cosf(3.14159265f * prog));
            float grad_scale = 1.0f / (float)(BATCH * CHUNK);

            double step_loss = 0.0;
            size_t base_offs[16];
            for (int b = 0; b < BATCH; b++) {
                base_offs[b] = chunk_order[sb * (size_t)BATCH + (size_t)b] * (size_t)CHUNK;
                hope_state_reset(&b_st[b]);
                hope_grad_zero(&b_gr[b]);
            }

            /* Continuous stream per chunk (no artificial newline reset); deterministic PKM step */
            #pragma omp parallel reduction(+:step_loss)
            {
                for (int t = 0; t < CHUNK; t++) {
                    int b;
                    #pragma omp for schedule(static)
                    for (b = 0; b < BATCH; b++) {
                        size_t pos = base_offs[b] + (size_t)t;
                        uint16_t tok = train_ids[pos];
                        uint16_t tgt = train_ids[pos + 1];
                        hope_forward_step(&model, &b_st[b], tok, true);
                        float pt = b_st[b].probs[tgt] > 1e-12f ? b_st[b].probs[tgt] : 1e-12f;
                        step_loss += -logf(pt);
                        hope_backward_step(&model, &b_st[b], tok, tgt, grad_scale, 0.04f, &b_gr[b]);
                    }

                    #pragma omp single
                    {
                        for (int bb = 0; bb < BATCH; bb++) {
                            size_t pos = base_offs[bb] + (size_t)t;
                            uint16_t tgt = train_ids[pos + 1];
                            hope_pkm_update(&model, &b_st[bb], tgt);
                        }
                    }
                }
            }

            hope_grad_zero(&tot_gr);
            for (int b = 0; b < BATCH; b++) hope_grad_accum(&tot_gr, &b_gr[b]);

            if (hope_grad_has_nan(&tot_gr)) {
                train_nans++;
                break;
            }

            hope_adamw_step(&model, &tot_gr, &opt, lr_now, 1e-4f, 1.0f);
            global_step++;
            ep_loss += step_loss;
            ep_toks += (size_t)(BATCH * CHUNK);
            total_train_toks += (size_t)(BATCH * CHUNK);

            if ((hope_time_sec() - t_tr0) >= TIME_BUDGET_SEC) break;
        }

        epochs_done = ep;
        double u_ppl = 0, u_acc = 0, c_ppl = 0, c_acc = 0;
        int val_nans = 0;
        hope_eval_stream(&model, val_ids, n_val, &u_ppl, &u_acc, &c_ppl, &c_acc, &val_nans);
        train_nans += val_nans;
        double dt_tr = hope_time_sec() - t_tr0;
        printf("  epoch %2d | train_ppl=%5.2f | val_unified_ppl=%5.2f (acc=%5.1f%%) | val_core_ppl=%5.2f (acc=%5.1f%%) | %.1fs\n",
               ep, exp(ep_loss / (double)(ep_toks > 0 ? ep_toks : 1)),
               u_ppl, u_acc, c_ppl, c_acc, dt_tr);
        fflush(stdout);

        if (train_nans > 0 || dt_tr >= TIME_BUDGET_SEC) break;
    }

    double train_time = hope_time_sec() - t_tr0;
    double train_tps  = (double)total_train_toks / (train_time > 1e-9 ? train_time : 1e-9);

    /* 4. G3-A: Unseen Val Generalization (Anti-Starvation Proof) */
    double u_ppl_before = 0, u_acc_before = 0, c_ppl_before = 0, c_acc_before = 0;
    int eval_nans = 0;
    hope_eval_stream(&model, val_ids, n_val, &u_ppl_before, &u_acc_before,
                     &c_ppl_before, &c_acc_before, &eval_nans);
    int pass_g3a = (u_ppl_before < 6.0) && (c_ppl_before < 7.0) && (train_nans + eval_nans == 0);
    printf("\nG3-A: unified_val_ppl=%.3f (acc=%.2f%%) | core_only_val_ppl=%.3f (acc=%.2f%%) | nans=%d -> %s\n",
           u_ppl_before, u_acc_before, c_ppl_before, c_acc_before,
           train_nans + eval_nans, pass_g3a ? "PASS" : "FAIL");

    /* 5. G3-B: 6 Unseen Autoregressive Completions (3 Python + 3 English) */
    const char *prompts[6] = {
        "def compute_margin(",
        "if mode == 'online' and len(stream) >",
        "def merge_buckets(",
        "When the quiet architect inspected the",
        "Because the decoder showed phase shift",
        "Q: Why use a sparse table in"
    };
    printf("\nG3-B (6 Unseen Autoregressive Completions, 48 BPE tokens):\n");
    HopeRng gen_rng;
    hope_rng_seed(&gen_rng, 20260303ULL);
    for (int i = 0; i < 6; i++) {
        uint16_t pids[256], gids[64];
        uint8_t dec[1024];
        size_t plen = bpe_encode(&model.bpe, (const uint8_t *)prompts[i], strlen(prompts[i]), pids, 256);
        size_t glen = hope_generate(&model, &b_st[0], pids, plen, gids, 48, 0.0f, &gen_rng);
        size_t dlen = bpe_decode(&model.bpe, gids, glen, dec, sizeof(dec));
        printf("  %d. Prompt \"%s\" -> \"", i + 1, prompts[i]);
        print_escaped(dec, dlen);
        printf("\"\n");
    }

    /* 6. G3-C: Live Zero-Replay Fact Injection (50 facts) & Revision (10 facts) — ZERO switches */
    const char *entities[50] = {
        "Zephyr", "Cobalt", "Vesper", "Kestrel", "Orchid", "Quartz", "Nautilus", "Falcon", "Saffron", "Tundra",
        "Beryl", "Cinder", "Drifter", "Ember", "Fjord", "Geyser", "Harbor", "Indigo", "Jasper", "Kelp",
        "Lantern", "Mirage", "Nebula", "Onyx", "Prism", "Quiver", "Raptor", "Solstice", "Topaz", "Umbra",
        "Vortex", "Willow", "Xenon", "Yarrow", "Zenith", "Albatross", "Basalt", "Canyon", "Dune", "Eclipse",
        "Flint", "Glacier", "Horizon", "Ivory", "Juniper", "Kodiak", "Lagoon", "Monolith", "Nimbus", "Obsidian"
    };
    const char *targets_init[50] = {
        "amber", "oslo", "cyan", "lima", "gold", "rome", "jade", "bern", "ruby", "kobe",
        "mint", "kiev", "plum", "lyon", "teal", "doha", "rose", "riga", "sage", "baku",
        "blue", "york", "gray", "peru", "lime", "fiji", "rust", "mali", "sand", "cuba",
        "pink", "oman", "navy", "toba", "pine", "bari", "snow", "nice", "clay", "pisa",
        "opal", "boon", "dusk", "hilo", "fern", "lugo", "moss", "giza", "ashy", "troy"
    };
    const char *targets_rev[10] = {
        "violet", "tokyo", "bronze", "cairo", "silver", "paris", "coral", "seoul", "ivory", "milan"
    };

    char line_buf[128];
    uint16_t fids[128];

    /* Stream 50 novel facts, 5 exposures each, ZERO replay of train.txt */
    for (int i = 0; i < 50; i++) {
        int nch = snprintf(line_buf, sizeof(line_buf), "Fact: %s is %s\n", entities[i], targets_init[i]);
        size_t flen = bpe_encode(&model.bpe, (const uint8_t *)line_buf, (size_t)nch, fids, 128);
        for (int e = 0; e < 5; e++) {
            hope_live_learn_stream(&model, &b_st[0], &b_gr[0], &opt, fids, flen, 0.0002f);
        }
    }

    /* Revise entities 0..9 to new targets, 5 exposures each, ZERO replay of 10..49 */
    for (int i = 0; i < 10; i++) {
        int nch = snprintf(line_buf, sizeof(line_buf), "Fact: %s is %s\n", entities[i], targets_rev[i]);
        size_t flen = bpe_encode(&model.bpe, (const uint8_t *)line_buf, (size_t)nch, fids, 128);
        for (int e = 0; e < 5; e++) {
            hope_live_learn_stream(&model, &b_st[0], &b_gr[0], &opt, fids, flen, 0.0002f);
        }
    }

    int retained_ok = 0, revised_ok = 0;
    for (int i = 0; i < 50; i++) {
        const char *expected = (i < 10) ? targets_rev[i] : targets_init[i];
        /* BPE v2 attaches leading spaces to words, so "Fact: <E> is" is always an exact prefix */
        int pn = snprintf(line_buf, sizeof(line_buf), "Fact: %s is", entities[i]);
        char exp_buf[64];
        int en = snprintf(exp_buf, sizeof(exp_buf), " %s\n", expected);
        uint16_t pids[128], gids[32];
        uint8_t dec[128];
        size_t plen = bpe_encode(&model.bpe, (const uint8_t *)line_buf, (size_t)pn, pids, 128);
        size_t glen = hope_generate(&model, &b_st[0], pids, plen, gids, 14, 0.0f, NULL);
        size_t dlen = bpe_decode(&model.bpe, gids, glen, dec, sizeof(dec) - 1);
        dec[dlen] = 0;
        int match = (dlen >= (size_t)en && memcmp(dec, exp_buf, (size_t)en) == 0);
        if (i < 10) revised_ok += match;
        else        retained_ok += match;
    }

    double u_ppl_after = 0, u_acc_after = 0, c_ppl_after = 0, c_acc_after = 0;
    int after_nans = 0;
    hope_eval_stream(&model, val_ids, n_val, &u_ppl_after, &u_acc_after,
                     &c_ppl_after, &c_acc_after, &after_nans);

    double ret_pct   = 100.0 * (double)retained_ok / 40.0;
    double rev_pct   = 100.0 * (double)revised_ok  / 10.0;
    double ppl_drift = 100.0 * (u_ppl_after - u_ppl_before) / (u_ppl_before > 1e-9 ? u_ppl_before : 1.0);
    int pass_g3c = (ret_pct >= 90.0) && (rev_pct >= 90.0) && (ppl_drift <= 2.0) && (after_nans == 0);

    printf("\nG3-C (Live Zero-Replay Fact Injection & Revision — ZERO switches):\n");
    printf("  Retained 40 untouched facts: %.2f%% (%d/40)\n", ret_pct, retained_ok);
    printf("  Revised 10 updated facts   : %.2f%% (%d/10)\n", rev_pct, revised_ok);
    printf("  Unseen val_ppl BEFORE edits: %.4f | AFTER edits: %.4f | Drift: %+.3f%%\n",
           u_ppl_before, u_ppl_after, ppl_drift);
    printf("  G3-C RESULT: %s\n", pass_g3c ? "PASS" : "FAIL");

    /* 7. G3-D: Checkpoint Save/Reload Exact Match (without holding two 100MB banks at once) */
    float *ref_logits = (float *)malloc(32U * (size_t)model.cfg.vocab_size * sizeof(float));
    hope_state_reset(&b_st[0]);
    for (int t = 0; t < 32 && (size_t)t < n_val; t++) {
        hope_forward_step(&model, &b_st[0], val_ids[t], false);
        memcpy(ref_logits + (size_t)t * (size_t)model.cfg.vocab_size,
               b_st[0].y_total, (size_t)model.cfg.vocab_size * sizeof(float));
    }

    int saved_ok = (hope_model_save(&model, ckpt_path) == 0);
    for (int b = 0; b < BATCH; b++) {
        hope_state_free(&b_st[b]);
        hope_grad_free(&b_gr[b]);
    }
    hope_grad_free(&tot_gr);
    hope_opt_free(&opt);
    hope_model_free(&model);

    int ckpt_ok = 0;
    double inf_tps = 0.0, ms_per_tok = 0.0, inf_chk = 0.0;
    if (saved_ok && hope_model_load(&model, ckpt_path) == 0) {
        HopeState st_eval;
        hope_state_init(&st_eval, &model);
        hope_state_reset(&st_eval);
        double max_diff = 0.0;
        for (int t = 0; t < 32 && (size_t)t < n_val; t++) {
            hope_forward_step(&model, &st_eval, val_ids[t], false);
            for (int v = 0; v < model.cfg.vocab_size; v++) {
                double d = fabs((double)ref_logits[(size_t)t * (size_t)model.cfg.vocab_size + (size_t)v]
                              - (double)st_eval.y_total[v]);
                if (d > max_diff) max_diff = d;
            }
        }
        ckpt_ok = (max_diff == 0.0);

        /* Honest pure-CPU single-stream inference speed over 4,000 tokens */
        const int N_INF = 4000;
        hope_state_reset(&st_eval);
        double t_inf0 = hope_time_sec();
        for (int t = 0; t < N_INF; t++) {
            uint16_t tk = val_ids[(size_t)t % n_val];
            hope_forward_step(&model, &st_eval, tk, false);
            inf_chk += (double)st_eval.y_total[0];
        }
        double dt_inf = hope_time_sec() - t_inf0;
        inf_tps = (double)N_INF / (dt_inf > 1e-9 ? dt_inf : 1e-9);
        ms_per_tok = 1000.0 / (inf_tps > 1e-9 ? inf_tps : 1e-9);

        hope_state_free(&st_eval);
        hope_model_free(&model);
    }

    double peak_mb = hope_peak_rss_mb();
    int pass_g3d = ckpt_ok && (inf_tps >= 300.0) && (peak_mb <= 180.0);
    int pass_all = pass_g3a && pass_g3c && pass_g3d && (dup_lines == 0);

    printf("\nG3-D (Checkpoint & Honest CPU Speed):\n");
    printf("  Checkpoint reload exact match: %s (%s)\n", ckpt_ok ? "PASS" : "FAIL", ckpt_path);
    printf("  Pure-CPU inference speed: %.1f tokens/sec (%.3f ms/token, chk=%.2f) | Peak RAM: %.2f MB\n",
           inf_tps, ms_per_tok, inf_chk, peak_mb);
    printf("  Pretraining: epochs=%d | train_toks/sec=%.1f | time=%.2fs | nans=%d\n",
           epochs_done, train_tps, train_time, train_nans);
    printf("  Total Gate 3 wall-clock: %.2fs\n", hope_time_sec() - t_all);
    printf("GATE 3 RESULT: %s\n", pass_all ? "PASS" : "FAIL");

    free(ref_logits);
    free(chunk_order);
    free(train_ids); free(val_ids);
    free(train_raw); free(val_raw);

    return pass_all ? 0 : 1;
}
