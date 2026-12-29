#include "hope/hippocampus.h"
#include "hope/common.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#  define HOPE_HIPPO_SSE2 1
#  include <emmintrin.h>
#else
#  define HOPE_HIPPO_SSE2 0
#endif

static void quantize_key64_i8(const float *k64, int8_t *q8, float *inv_norm_out) {
    float max_abs = 0.0f;
    for (int i = 0; i < HIPPO_KEY_DIM; i++) {
        float a = fabsf(k64[i]);
        if (a > max_abs) max_abs = a;
    }
    if (max_abs < 1e-12f) {
        memset(q8, 0, HIPPO_KEY_DIM);
        *inv_norm_out = 0.0f;
        return;
    }
    float inv = 127.0f / max_abs;
    int32_t ss = 0;
    for (int i = 0; i < HIPPO_KEY_DIM; i++) {
        float v = k64[i] * inv;
        int iv = (int)(v >= 0.0f ? (v + 0.5f) : (v - 0.5f));
        if (iv >  127) iv =  127;
        if (iv < -127) iv = -127;
        q8[i] = (int8_t)iv;
        ss += iv * iv;
    }
    *inv_norm_out = (ss > 0) ? (1.0f / sqrtf((float)ss)) : 0.0f;
}

static void quantize_key64_i16(const float *k64, int16_t *q16, float *inv_norm_out) {
    float max_abs = 0.0f;
    for (int i = 0; i < HIPPO_KEY_DIM; i++) {
        float a = fabsf(k64[i]);
        if (a > max_abs) max_abs = a;
    }
    if (max_abs < 1e-12f) {
        memset(q16, 0, HIPPO_KEY_DIM * sizeof(int16_t));
        *inv_norm_out = 0.0f;
        return;
    }
    float inv = 127.0f / max_abs;
    int32_t ss = 0;
    for (int i = 0; i < HIPPO_KEY_DIM; i++) {
        float v = k64[i] * inv;
        int iv = (int)(v >= 0.0f ? (v + 0.5f) : (v - 0.5f));
        if (iv >  127) iv =  127;
        if (iv < -127) iv = -127;
        q16[i] = (int16_t)iv;
        ss += iv * iv;
    }
    *inv_norm_out = (ss > 0) ? (1.0f / sqrtf((float)ss)) : 0.0f;
}

int hippo_init(HopeHippocampus *hip, int d_model, int mid_layer) {
    memset(hip, 0, sizeof(*hip));
    if (d_model <= 0) return -1;
    hip->enabled          = false;
    hip->d_in             = 3 * d_model;
    hip->mid_layer        = mid_layer;
    hip->recall_thresh    = 0.58f;
    hip->overwrite_thresh = 0.88f;
    hip->next_ts          = 1ULL;

    hip->W_mem_k = (float *)calloc((size_t)HIPPO_KEY_DIM * (size_t)hip->d_in, sizeof(float));
    hip->w_write = (float *)calloc((size_t)hip->d_in, sizeof(float));
    hip->write_thresh = 0.72f;
    if (!hip->W_mem_k || !hip->w_write) {
        hippo_free(hip);
        return -1;
    }
    return 0;
}

void hippo_free(HopeHippocampus *hip) {
    free(hip->W_mem_k);
    free(hip->w_write);
    free(hip->episodes);
    memset(hip, 0, sizeof(*hip));
}

void hippo_clear_episodes(HopeHippocampus *hip) {
    hip->n_episodes = 0;
    hip->next_ts    = 1ULL;
}

void hippo_project_key(const HopeHippocampus *hip, const float *feat_2d, float *key64_out) {
    const int Din = hip->d_in;
    float ss = 0.0f;
    for (int r = 0; r < HIPPO_KEY_DIM; r++) {
        const float *row = hip->W_mem_k + (size_t)r * (size_t)Din;
        float v = hip->b_mem_k[r];
#if HOPE_HIPPO_SSE2
        __m128 acc = _mm_setzero_ps();
        int j = 0;
        for (; j + 3 < Din; j += 4) {
            acc = _mm_add_ps(acc, _mm_mul_ps(_mm_loadu_ps(row + j), _mm_loadu_ps(feat_2d + j)));
        }
        __m128 shuf = _mm_shuffle_ps(acc, acc, _MM_SHUFFLE(2, 3, 0, 1));
        acc = _mm_add_ps(acc, shuf);
        shuf = _mm_movehl_ps(shuf, acc);
        acc = _mm_add_ss(acc, shuf);
        v += _mm_cvtss_f32(acc);
        for (; j < Din; j++) v += row[j] * feat_2d[j];
#else
        for (int j = 0; j < Din; j++) v += row[j] * feat_2d[j];
#endif
        key64_out[r] = v;
        ss += v * v;
    }
    float inv = 1.0f / sqrtf(ss + 1e-8f);
    for (int r = 0; r < HIPPO_KEY_DIM; r++) key64_out[r] *= inv;
}

float hippo_score_write(const HopeHippocampus *hip, const float *feat_3d) {
    if (!hip || !hip->has_write_gate || !hip->w_write) return 0.0f;
    float v = hip->b_write;
    for (int j = 0; j < hip->d_in; j++) v += hip->w_write[j] * feat_3d[j];
    return hope_sigmoid_f(v);
}

float hippo_cosine_q8(const int16_t *q16, float q_inv_norm, const HippoEpisode *ep) {
    if (q_inv_norm <= 0.0f || ep->inv_norm <= 0.0f) return -1.0f;
#if HOPE_HIPPO_SSE2
    __m128i acc0 = _mm_setzero_si128();
    __m128i acc1 = _mm_setzero_si128();
    __m128i zero = _mm_setzero_si128();
    const int8_t *k = ep->key_q8;
    for (int i = 0; i < HIPPO_KEY_DIM; i += 16) {
        __m128i vk = _mm_loadu_si128((const __m128i *)(k + i));
        __m128i k_lo = _mm_srai_epi16(_mm_unpacklo_epi8(zero, vk), 8);
        __m128i k_hi = _mm_srai_epi16(_mm_unpackhi_epi8(zero, vk), 8);
        __m128i vq0  = _mm_loadu_si128((const __m128i *)(q16 + i));
        __m128i vq1  = _mm_loadu_si128((const __m128i *)(q16 + i + 8));
        acc0 = _mm_add_epi32(acc0, _mm_madd_epi16(k_lo, vq0));
        acc1 = _mm_add_epi32(acc1, _mm_madd_epi16(k_hi, vq1));
    }
    acc0 = _mm_add_epi32(acc0, acc1);
    __m128i shuf = _mm_shuffle_epi32(acc0, _MM_SHUFFLE(2, 3, 0, 1));
    acc0 = _mm_add_epi32(acc0, shuf);
    shuf = _mm_shuffle_epi32(acc0, _MM_SHUFFLE(1, 0, 3, 2));
    acc0 = _mm_add_epi32(acc0, shuf);
    int32_t dot = _mm_cvtsi128_si32(acc0);
#else
    int32_t dot = 0;
    for (int i = 0; i < HIPPO_KEY_DIM; i++) dot += (int32_t)ep->key_q8[i] * (int32_t)q16[i];
#endif
    return (float)dot * (q_inv_norm * ep->inv_norm);
}

int hippo_store_u32(HopeHippocampus *hip, const float *key64,
                    const uint32_t *toks, uint16_t n_toks, bool *was_overwrite_out) {
    if (!hip || !key64 || !toks || n_toks == 0) return -1;
    if (n_toks > HIPPO_MAX_TOKS) n_toks = HIPPO_MAX_TOKS;

    int16_t q16[HIPPO_KEY_DIM];
    float q_inv = 0.0f;
    quantize_key64_i16(key64, q16, &q_inv);

    /* Exact scan to check for direct high-similarity contradiction -> in-place overwrite */
    int best_idx = -1;
    float best_sim = -2.0f;
    for (uint32_t i = 0; i < hip->n_episodes; i++) {
        if (!(hip->episodes[i].flags & 1U)) continue;
        float s = hippo_cosine_q8(q16, q_inv, &hip->episodes[i]);
        if (s > best_sim) {
            best_sim = s;
            best_idx = (int)i;
        }
    }

    int target_idx = -1;
    bool overwrote = false;
    if (best_idx >= 0 && best_sim >= hip->overwrite_thresh) {
        target_idx = best_idx;
        overwrote = true;
    } else {
        if (hip->n_episodes >= HIPPO_MAX_EPISODES) {
            /* Evict oldest episode if hard cap reached */
            uint64_t oldest_ts = hip->episodes[0].timestamp;
            target_idx = 0;
            for (uint32_t i = 1; i < hip->n_episodes; i++) {
                if (hip->episodes[i].timestamp < oldest_ts) {
                    oldest_ts = hip->episodes[i].timestamp;
                    target_idx = (int)i;
                }
            }
        } else {
            if (hip->n_episodes >= hip->cap_episodes) {
                uint32_t new_cap = hip->cap_episodes ? (hip->cap_episodes * 2U) : 256U;
                if (new_cap > HIPPO_MAX_EPISODES) new_cap = HIPPO_MAX_EPISODES;
                HippoEpisode *ne = (HippoEpisode *)realloc(hip->episodes, (size_t)new_cap * sizeof(HippoEpisode));
                if (!ne) return -1;
                hip->episodes = ne;
                hip->cap_episodes = new_cap;
            }
            target_idx = (int)(hip->n_episodes++);
        }
    }

    HippoEpisode *ep = &hip->episodes[target_idx];
    memset(ep, 0, sizeof(*ep));
    quantize_key64_i8(key64, ep->key_q8, &ep->inv_norm);
    ep->timestamp = hip->next_ts++;
    ep->n_toks = n_toks;
    memcpy(ep->toks, toks, (size_t)n_toks * sizeof(uint32_t));
    ep->flags = 1U;

    if (was_overwrite_out) *was_overwrite_out = overwrote;
    return target_idx;
}

int hippo_store(HopeHippocampus *hip, const float *key64,
                const uint16_t *toks, uint16_t n_toks, bool *was_overwrite_out) {
    if (!toks || n_toks == 0) return -1;
    if (n_toks > HIPPO_MAX_TOKS) n_toks = HIPPO_MAX_TOKS;
    uint32_t tmp[HIPPO_MAX_TOKS];
    for (uint16_t i = 0; i < n_toks; i++) tmp[i] = (uint32_t)toks[i];
    return hippo_store_u32(hip, key64, tmp, n_toks, was_overwrite_out);
}

int hippo_query(const HopeHippocampus *hip, const float *key64,
                int max_k, HippoMatch *matches_out) {
    if (!hip || !hip->enabled || hip->n_episodes == 0 || max_k <= 0 || !matches_out) return 0;

    int16_t q16[HIPPO_KEY_DIM];
    float q_inv = 0.0f;
    quantize_key64_i16(key64, q16, &q_inv);
    if (q_inv <= 0.0f) return 0;

    int found = 0;
    const float thresh = hip->recall_thresh;

    for (uint32_t i = 0; i < hip->n_episodes; i++) {
        const HippoEpisode *ep = &hip->episodes[i];
        if (!(ep->flags & 1U)) continue;
        float sim = hippo_cosine_q8(q16, q_inv, ep);
        if (sim < thresh) continue;

        if (found < max_k) {
            matches_out[found].idx = (int)i;
            matches_out[found].sim = sim;
            matches_out[found].timestamp = ep->timestamp;
            found++;
        } else {
            /* Replace lowest similarity among current top-K */
            int min_pos = 0;
            for (int k = 1; k < max_k; k++) {
                if (matches_out[k].sim < matches_out[min_pos].sim) min_pos = k;
            }
            if (sim > matches_out[min_pos].sim) {
                matches_out[min_pos].idx = (int)i;
                matches_out[min_pos].sim = sim;
                matches_out[min_pos].timestamp = ep->timestamp;
            }
        }
    }

    /* Relative margin pruning: keep secondary matches only when close to top match
       (preserves chronological updates like "lives in" -> "moved to", drops unrelated noise) */
    if (found > 1) {
        float best_sim = matches_out[0].sim;
        for (int i = 1; i < found; i++) {
            if (matches_out[i].sim > best_sim) best_sim = matches_out[i].sim;
        }
        float min_keep = best_sim - 0.22f;
        int keep = 0;
        for (int i = 0; i < found; i++) {
            if (matches_out[i].sim >= min_keep) {
                matches_out[keep++] = matches_out[i];
            }
        }
        found = keep;
    }

    /* Sort resonant matches CHRONOLOGICALLY (ascending timestamp) so Core trusts newest! */
    for (int i = 1; i < found; i++) {
        HippoMatch key = matches_out[i];
        int j = i - 1;
        while (j >= 0 && matches_out[j].timestamp > key.timestamp) {
            matches_out[j + 1] = matches_out[j];
            j--;
        }
        matches_out[j + 1] = key;
    }

    return found;
}

/* Legacy v1/v2 episode structs for 100% backward-compatible load */
typedef struct {
    int8_t   key_q8[HIPPO_KEY_DIM];
    float    inv_norm;
    uint64_t timestamp;
    uint16_t toks[HIPPO_MAX_TOKS_V1];
    uint16_t n_toks;
    uint16_t flags;
} HippoEpisodeV1;

typedef struct {
    int8_t   key_q8[HIPPO_KEY_DIM];
    float    inv_norm;
    uint64_t timestamp;
    uint16_t toks[HIPPO_MAX_TOKS_V2];
    uint16_t n_toks;
    uint16_t flags;
} HippoEpisodeV2;

int hippo_save(const HopeHippocampus *hip, FILE *fp) {
    int ok = 1;
    uint32_t hflags = (hip->enabled ? 1U : 0U)
                    | (hip->has_write_gate ? 2U : 0U)
                    | 8U; /* bit 3: v3 uint32_t[128] HippoEpisode layout */
    uint32_t hdr[4] = {
        hflags,
        (uint32_t)hip->d_in,
        (uint32_t)hip->mid_layer,
        hip->n_episodes
    };
    float thresh[2] = { hip->recall_thresh, hip->overwrite_thresh };
    ok &= (fwrite(hdr, sizeof(uint32_t), 4, fp) == 4);
    ok &= (fwrite(thresh, sizeof(float), 2, fp) == 2);
    ok &= (fwrite(&hip->next_ts, sizeof(uint64_t), 1, fp) == 1);
    size_t nW = (size_t)HIPPO_KEY_DIM * (size_t)hip->d_in;
    ok &= (fwrite(hip->W_mem_k, sizeof(float), nW, fp) == nW);
    ok &= (fwrite(hip->b_mem_k, sizeof(float), HIPPO_KEY_DIM, fp) == HIPPO_KEY_DIM);
    if (hip->has_write_gate && hip->w_write) {
        float wb[2] = { hip->b_write, hip->write_thresh };
        ok &= (fwrite(wb, sizeof(float), 2, fp) == 2);
        ok &= (fwrite(hip->w_write, sizeof(float), (size_t)hip->d_in, fp) == (size_t)hip->d_in);
    }
    if (hip->n_episodes > 0) {
        ok &= (fwrite(hip->episodes, sizeof(HippoEpisode), hip->n_episodes, fp) == hip->n_episodes);
    }
    return ok ? 0 : -1;
}

int hippo_load(HopeHippocampus *hip, FILE *fp) {
    uint32_t hdr[4] = {0, 0, 0, 0};
    float thresh[2] = {0.58f, 0.88f};
    uint64_t next_ts = 1ULL;
    if (fread(hdr, sizeof(uint32_t), 4, fp) != 4 ||
        fread(thresh, sizeof(float), 2, fp) != 2 ||
        fread(&next_ts, sizeof(uint64_t), 1, fp) != 1) {
        return -1;
    }
    int d_in = (int)hdr[1];
    int mid_layer = (int)hdr[2];
    uint32_t n_ep = hdr[3];
    if (d_in <= 0 || n_ep > HIPPO_MAX_EPISODES) return -1;

    hippo_free(hip);
    memset(hip, 0, sizeof(*hip));
    hip->d_in             = d_in;
    hip->mid_layer        = mid_layer;
    hip->enabled          = ((hdr[0] & 1U) != 0U);
    hip->has_write_gate   = ((hdr[0] & 2U) != 0U);
    hip->recall_thresh    = thresh[0];
    hip->overwrite_thresh = thresh[1];
    hip->write_thresh     = 0.72f;
    hip->next_ts          = next_ts;
    hip->W_mem_k          = (float *)calloc((size_t)HIPPO_KEY_DIM * (size_t)d_in, sizeof(float));
    hip->w_write          = (float *)calloc((size_t)d_in, sizeof(float));
    if (!hip->W_mem_k || !hip->w_write) { hippo_free(hip); return -1; }

    int ok = 1;
    size_t nW = (size_t)HIPPO_KEY_DIM * (size_t)d_in;
    ok &= (fread(hip->W_mem_k, sizeof(float), nW, fp) == nW);
    ok &= (fread(hip->b_mem_k, sizeof(float), HIPPO_KEY_DIM, fp) == HIPPO_KEY_DIM);
    if (ok && hip->has_write_gate) {
        float wb[2] = { 0.0f, 0.72f };
        ok &= (fread(wb, sizeof(float), 2, fp) == 2);
        hip->b_write      = wb[0];
        hip->write_thresh = wb[1];
        ok &= (fread(hip->w_write, sizeof(float), (size_t)d_in, fp) == (size_t)d_in);
    }
    if (ok && n_ep > 0) {
        hip->episodes = (HippoEpisode *)calloc((size_t)n_ep, sizeof(HippoEpisode));
        if (!hip->episodes) { hippo_free(hip); return -1; }
        hip->cap_episodes = n_ep;
        hip->n_episodes   = n_ep;
        if ((hdr[0] & 8U) != 0U) {
            ok &= (fread(hip->episodes, sizeof(HippoEpisode), n_ep, fp) == n_ep);
        } else if ((hdr[0] & 4U) != 0U) {
            /* Legacy v2 uint16_t[128] layout -> widen cleanly into uint32_t[128] */
            for (uint32_t i = 0; i < n_ep && ok; i++) {
                HippoEpisodeV2 old_ep;
                if (fread(&old_ep, sizeof(HippoEpisodeV2), 1, fp) != 1) {
                    ok = 0;
                    break;
                }
                HippoEpisode *dst = &hip->episodes[i];
                memcpy(dst->key_q8, old_ep.key_q8, HIPPO_KEY_DIM);
                dst->inv_norm  = old_ep.inv_norm;
                dst->timestamp = old_ep.timestamp;
                uint16_t nt = old_ep.n_toks;
                if (nt > HIPPO_MAX_TOKS) nt = HIPPO_MAX_TOKS;
                for (uint16_t k = 0; k < nt; k++) dst->toks[k] = (uint32_t)old_ep.toks[k];
                dst->n_toks = nt;
                dst->flags  = old_ep.flags;
            }
        } else {
            /* Legacy v1 uint16_t[32] layout -> widen cleanly into uint32_t[128] */
            for (uint32_t i = 0; i < n_ep && ok; i++) {
                HippoEpisodeV1 old_ep;
                if (fread(&old_ep, sizeof(HippoEpisodeV1), 1, fp) != 1) {
                    ok = 0;
                    break;
                }
                HippoEpisode *dst = &hip->episodes[i];
                memcpy(dst->key_q8, old_ep.key_q8, HIPPO_KEY_DIM);
                dst->inv_norm  = old_ep.inv_norm;
                dst->timestamp = old_ep.timestamp;
                uint16_t nt = old_ep.n_toks;
                if (nt > HIPPO_MAX_TOKS_V1) nt = HIPPO_MAX_TOKS_V1;
                for (uint16_t k = 0; k < nt; k++) dst->toks[k] = (uint32_t)old_ep.toks[k];
                dst->n_toks = nt;
                dst->flags  = old_ep.flags;
            }
        }
    }
    if (!ok) {
        hippo_free(hip);
        return -1;
    }
    return 0;
}
