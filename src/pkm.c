#include "hope/pkm.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#  define HOPE_PKM_SSE2 1
#  include <emmintrin.h>
#else
#  define HOPE_PKM_SSE2 0
#endif

/*
 * Pillar 2 (Pathway A): 65,536-Slot Product-Key Extreme Sparse Memory
 *                       with Sparse Top-32 Logit Rows (SSE2 accelerated)
 *
 *   N = 256 x 256 = 65,536 logical slots, K = 8 active (0.0122%)
 *   Fixed deterministic unit-norm sub-keys C1, C2 in R^{256 x 32} (zero key drift)
 *   Each active slot stores <= 32 (tok_id, val) pairs (~196 bytes/slot vs 64 KB dense at V=16K)
 */

#define PKM_UPD_TOPM 16

static int pkm_ensure_capacity(PkmMemory *pkm, uint32_t need) {
    if (need <= pkm->row_cap) return 0;
    uint32_t new_cap = (pkm->row_cap > 0) ? pkm->row_cap : 256U;
    while (new_cap < need) {
        new_cap = (new_cap >= (PKM_NUM_SLOTS / 2U)) ? (uint32_t)PKM_NUM_SLOTS : (new_cap * 2U);
    }
    if (new_cap > (uint32_t)PKM_NUM_SLOTS) new_cap = (uint32_t)PKM_NUM_SLOTS;

    uint32_t *new_r2s = (uint32_t *)realloc(pkm->row_to_slot, (size_t)new_cap * sizeof(uint32_t));
    if (!new_r2s) return -1;
    pkm->row_to_slot = new_r2s;

    PkmSparseRow *new_rows = (PkmSparseRow *)realloc(pkm->rows, (size_t)new_cap * sizeof(PkmSparseRow));
    if (!new_rows) return -1;
    pkm->rows    = new_rows;
    pkm->row_cap = new_cap;
    return 0;
}

static PkmSparseRow *pkm_get_or_alloc_row(PkmMemory *pkm, uint32_t slot_id) {
    int32_t r = pkm->slot_to_row[slot_id];
    if (r >= 0) return &pkm->rows[r];
    if (pkm_ensure_capacity(pkm, pkm->n_rows + 1U) != 0) return NULL;
    uint32_t idx = pkm->n_rows++;
    pkm->slot_to_row[slot_id] = (int32_t)idx;
    pkm->row_to_slot[idx]     = slot_id;
    memset(&pkm->rows[idx], 0, sizeof(PkmSparseRow));
    return &pkm->rows[idx];
}

static inline float clamp_val(float v, float clip) {
    if (v >  clip) return  clip;
    if (v < -clip) return -clip;
    return v;
}

static void sparse_row_add(PkmSparseRow *row, uint16_t tid, float delta, float clip) {
    int cnt = (int)row->count;
    for (int j = 0; j < cnt; j++) {
        if (row->ids[j] == tid) {
            row->vals[j] = clamp_val(row->vals[j] + delta, clip);
            return;
        }
    }
    float nv = clamp_val(delta, clip);
    if (cnt < PKM_ROW_NNZ) {
        row->ids[cnt]  = tid;
        row->vals[cnt] = nv;
        row->count     = (uint16_t)(cnt + 1);
        return;
    }
    /* Evict smallest-magnitude entry if new magnitude exceeds it */
    int min_j = 0;
    float min_a = fabsf(row->vals[0]);
    for (int j = 1; j < PKM_ROW_NNZ; j++) {
        float a = fabsf(row->vals[j]);
        if (a < min_a) { min_a = a; min_j = j; }
    }
    if (fabsf(nv) > min_a) {
        row->ids[min_j]  = tid;
        row->vals[min_j] = nv;
    }
}

int pkm_slot_set_val(PkmMemory *pkm, uint32_t slot_id, uint16_t out_idx, float val) {
    if (slot_id >= (uint32_t)PKM_NUM_SLOTS || (int)out_idx >= pkm->cfg.d_out) return -1;
    PkmSparseRow *row = pkm_get_or_alloc_row(pkm, slot_id);
    if (!row) return -1;
    int cnt = (int)row->count;
    for (int j = 0; j < cnt; j++) {
        if (row->ids[j] == out_idx) {
            row->vals[j] = val;
            return 0;
        }
    }
    if (cnt < PKM_ROW_NNZ) {
        row->ids[cnt]  = out_idx;
        row->vals[cnt] = val;
        row->count     = (uint16_t)(cnt + 1);
        return 0;
    }
    int min_j = 0;
    float min_a = fabsf(row->vals[0]);
    for (int j = 1; j < PKM_ROW_NNZ; j++) {
        float a = fabsf(row->vals[j]);
        if (a < min_a) { min_a = a; min_j = j; }
    }
    row->ids[min_j]  = out_idx;
    row->vals[min_j] = val;
    return 0;
}

int pkm_init(PkmMemory *pkm, const PkmConfig *cfg, uint64_t key_seed) {
    memset(pkm, 0, sizeof(*pkm));
    pkm->cfg = *cfg;
    if (pkm->cfg.tau <= 0.0f) pkm->cfg.tau = 0.05f;
    if (pkm->cfg.val_clip <= 0.0f) pkm->cfg.val_clip = 12.0f;

    pkm->C1 = (float *)malloc((size_t)PKM_SUBKEYS * PKM_SUB_DIM * sizeof(float));
    pkm->C2 = (float *)malloc((size_t)PKM_SUBKEYS * PKM_SUB_DIM * sizeof(float));
    pkm->slot_to_row = (int32_t *)malloc((size_t)PKM_NUM_SLOTS * sizeof(int32_t));
    if (!pkm->C1 || !pkm->C2 || !pkm->slot_to_row) {
        pkm_free(pkm);
        return -1;
    }
    for (int i = 0; i < PKM_NUM_SLOTS; i++) pkm->slot_to_row[i] = -1;

    HopeRng rng;
    hope_rng_seed(&rng, key_seed);

    for (int i = 0; i < PKM_SUBKEYS; i++) {
        float *r1 = pkm->C1 + (size_t)i * PKM_SUB_DIM;
        for (int d = 0; d < PKM_SUB_DIM; d++) r1[d] = hope_rng_normal_f(&rng);
        hope_l2_normalize_f(r1, PKM_SUB_DIM, 1e-8f);
    }
    for (int i = 0; i < PKM_SUBKEYS; i++) {
        float *r2 = pkm->C2 + (size_t)i * PKM_SUB_DIM;
        for (int d = 0; d < PKM_SUB_DIM; d++) r2[d] = hope_rng_normal_f(&rng);
        hope_l2_normalize_f(r2, PKM_SUB_DIM, 1e-8f);
    }

    return 0;
}

void pkm_reset_values(PkmMemory *pkm) {
    if (pkm->slot_to_row) {
        for (uint32_t r = 0; r < pkm->n_rows; r++) {
            pkm->slot_to_row[pkm->row_to_slot[r]] = -1;
        }
    }
    pkm->n_rows = 0;
}

void pkm_free(PkmMemory *pkm) {
    free(pkm->C1);
    free(pkm->C2);
    free(pkm->slot_to_row);
    free(pkm->row_to_slot);
    free(pkm->rows);
    memset(pkm, 0, sizeof(*pkm));
}

static inline float dot32(const float *a, const float *b) {
#if HOPE_PKM_SSE2
    __m128 s0 = _mm_mul_ps(_mm_loadu_ps(a +  0), _mm_loadu_ps(b +  0));
    __m128 s1 = _mm_mul_ps(_mm_loadu_ps(a +  4), _mm_loadu_ps(b +  4));
    s0 = _mm_add_ps(s0, _mm_mul_ps(_mm_loadu_ps(a +  8), _mm_loadu_ps(b +  8)));
    s1 = _mm_add_ps(s1, _mm_mul_ps(_mm_loadu_ps(a + 12), _mm_loadu_ps(b + 12)));
    s0 = _mm_add_ps(s0, _mm_mul_ps(_mm_loadu_ps(a + 16), _mm_loadu_ps(b + 16)));
    s1 = _mm_add_ps(s1, _mm_mul_ps(_mm_loadu_ps(a + 20), _mm_loadu_ps(b + 20)));
    s0 = _mm_add_ps(s0, _mm_mul_ps(_mm_loadu_ps(a + 24), _mm_loadu_ps(b + 24)));
    s1 = _mm_add_ps(s1, _mm_mul_ps(_mm_loadu_ps(a + 28), _mm_loadu_ps(b + 28)));
    __m128 sum = _mm_add_ps(s0, s1);
    __m128 shuf = _mm_shuffle_ps(sum, sum, _MM_SHUFFLE(2, 3, 0, 1));
    sum = _mm_add_ps(sum, shuf);
    shuf = _mm_movehl_ps(shuf, sum);
    sum = _mm_add_ss(sum, shuf);
    return _mm_cvtss_f32(sum);
#else
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int d = 0; d < 32; d += 4) {
        s0 += a[d + 0] * b[d + 0];
        s1 += a[d + 1] * b[d + 1];
        s2 += a[d + 2] * b[d + 2];
        s3 += a[d + 3] * b[d + 3];
    }
    return (s0 + s1) + (s2 + s3);
#endif
}

static void select_top16(const float *scores, int *top_idx, float *top_val) {
    int min_pos = 0;
    float min_val = scores[0];
    for (int i = 0; i < PKM_TOPM; i++) {
        top_idx[i] = i;
        top_val[i] = scores[i];
        if (scores[i] < min_val) {
            min_val = scores[i];
            min_pos = i;
        }
    }
    for (int i = PKM_TOPM; i < PKM_SUBKEYS; i++) {
        float v = scores[i];
        if (v > min_val) {
            top_idx[min_pos] = i;
            top_val[min_pos] = v;
            min_pos = 0;
            min_val = top_val[0];
            for (int k = 1; k < PKM_TOPM; k++) {
                if (top_val[k] < min_val) {
                    min_val = top_val[k];
                    min_pos = k;
                }
            }
        }
    }
}

void pkm_query(const PkmMemory *pkm, const float *q64, float *y_out, PkmLookup *lookup) {
    const int Dout = pkm->cfg.d_out;
    memset(y_out, 0, (size_t)Dout * sizeof(float));

    /* Fast path: when memory is empty and caller does not need lookup indices */
    if (pkm->n_rows == 0 && !lookup) return;

    float q1[PKM_SUB_DIM], q2[PKM_SUB_DIM];
    memcpy(q1, q64, PKM_SUB_DIM * sizeof(float));
    memcpy(q2, q64 + PKM_SUB_DIM, PKM_SUB_DIM * sizeof(float));
    hope_l2_normalize_f(q1, PKM_SUB_DIM, 1e-8f);
    hope_l2_normalize_f(q2, PKM_SUB_DIM, 1e-8f);

    float s1[PKM_SUBKEYS], s2[PKM_SUBKEYS];
    for (int i = 0; i < PKM_SUBKEYS; i++) {
        s1[i] = dot32(pkm->C1 + (size_t)i * PKM_SUB_DIM, q1);
        s2[i] = dot32(pkm->C2 + (size_t)i * PKM_SUB_DIM, q2);
    }

    int   t1_idx[PKM_TOPM], t2_idx[PKM_TOPM];
    float t1_val[PKM_TOPM], t2_val[PKM_TOPM];
    select_top16(s1, t1_idx, t1_val);
    select_top16(s2, t2_idx, t2_val);

    int   best_slots[PKM_TOP_K];
    float best_scores[PKM_TOP_K];
    int   filled = 0;
    int   min_pos = 0;
    float min_val = 1e30f;

    for (int a = 0; a < PKM_TOPM; a++) {
        float va = t1_val[a];
        int   ia = t1_idx[a] * PKM_SUBKEYS;
        for (int b = 0; b < PKM_TOPM; b++) {
            float sc = va + t2_val[b];
            int   slot = ia + t2_idx[b];
            if (filled < PKM_TOP_K) {
                best_slots[filled] = slot;
                best_scores[filled] = sc;
                if (sc < min_val) {
                    min_val = sc;
                    min_pos = filled;
                }
                filled++;
            } else if (sc > min_val) {
                best_slots[min_pos] = slot;
                best_scores[min_pos] = sc;
                min_pos = 0;
                min_val = best_scores[0];
                for (int k = 1; k < PKM_TOP_K; k++) {
                    if (best_scores[k] < min_val) {
                        min_val = best_scores[k];
                        min_pos = k;
                    }
                }
            }
        }
    }

    float max_sc = best_scores[0];
    for (int m = 1; m < PKM_TOP_K; m++) {
        if (best_scores[m] > max_sc) max_sc = best_scores[m];
    }
    float inv_tau = 1.0f / pkm->cfg.tau;
    float w[PKM_TOP_K];
    float sum_w = 0.0f;
    for (int m = 0; m < PKM_TOP_K; m++) {
        float e = expf((best_scores[m] - max_sc) * inv_tau);
        w[m] = e;
        sum_w += e;
    }
    float inv_sum = 1.0f / (sum_w > 1e-30f ? sum_w : 1e-30f);
    for (int m = 0; m < PKM_TOP_K; m++) {
        w[m] *= inv_sum;
        if (lookup) {
            lookup->slot_ids[m] = best_slots[m];
            lookup->weights[m]  = w[m];
        }
    }

    if (pkm->n_rows == 0) return;

    /* Sparse scatter-accumulate (<= 8 * 32 = 256 ops regardless of V=4K or V=16K!) */
    for (int m = 0; m < PKM_TOP_K; m++) {
        int32_t r = pkm->slot_to_row[best_slots[m]];
        if (r < 0) continue;
        const float wm = w[m];
        const PkmSparseRow *row = &pkm->rows[r];
        const int cnt = (int)row->count;
        for (int j = 0; j < cnt; j++) {
            y_out[row->ids[j]] += wm * row->vals[j];
        }
    }
}

void pkm_update_sparse(PkmMemory *pkm, const PkmLookup *lookup,
                       const float *err_out, float lr, float active_wd) {
    if (lr <= 0.0f && active_wd <= 0.0f) return;
    const int Dout = pkm->cfg.d_out;
    const float clip = pkm->cfg.val_clip;
    const float keep = 1.0f - active_wd;

    /* Scale-invariant NLMS / Kaczmarz normalization so Delta y_pkm == lr * err_out */
    float w2 = 0.0f;
    for (int m = 0; m < PKM_TOP_K; m++) w2 += lookup->weights[m] * lookup->weights[m];
    const float eff_lr = lr / (w2 + 1e-6f);

    if (Dout <= PKM_ROW_NNZ) {
        /* Exact dense-equivalent update when d_out <= 32 (e.g. Gate 2 G2-A/G2-B) */
        for (int m = 0; m < PKM_TOP_K; m++) {
            float step = eff_lr * lookup->weights[m];
            PkmSparseRow *row = pkm_get_or_alloc_row(pkm, (uint32_t)lookup->slot_ids[m]);
            if (!row) continue;
            if (row->count == 0) {
                row->count = (uint16_t)Dout;
                for (int v = 0; v < Dout; v++) {
                    row->ids[v]  = (uint16_t)v;
                    row->vals[v] = clamp_val(step * err_out[v], clip);
                }
            } else {
                for (int v = 0; v < Dout; v++) {
                    float cur = (active_wd > 0.0f) ? (row->vals[v] * keep) : row->vals[v];
                    row->vals[v] = clamp_val(cur + step * err_out[v], clip);
                }
            }
        }
        return;
    }

    /* Large-vocabulary sparse update: extract top-16 largest |err_out[v]| tokens (> 1e-3) */
    uint16_t top_id[PKM_UPD_TOPM];
    float    top_err[PKM_UPD_TOPM];
    float    top_abs[PKM_UPD_TOPM];
    int      n_top = 0;
    int      min_pos = 0;
    float    min_abs = 1e30f;

    for (int v = 0; v < Dout; v++) {
        float ev = err_out[v];
        float av = fabsf(ev);
        if (av <= 1e-3f) continue;
        if (n_top < PKM_UPD_TOPM) {
            top_id[n_top]  = (uint16_t)v;
            top_err[n_top] = ev;
            top_abs[n_top] = av;
            if (av < min_abs) { min_abs = av; min_pos = n_top; }
            n_top++;
        } else if (av > min_abs) {
            top_id[min_pos]  = (uint16_t)v;
            top_err[min_pos] = ev;
            top_abs[min_pos] = av;
            min_pos = 0;
            min_abs = top_abs[0];
            for (int k = 1; k < PKM_UPD_TOPM; k++) {
                if (top_abs[k] < min_abs) { min_abs = top_abs[k]; min_pos = k; }
            }
        }
    }

    for (int m = 0; m < PKM_TOP_K; m++) {
        float step = eff_lr * lookup->weights[m];
        PkmSparseRow *row = pkm_get_or_alloc_row(pkm, (uint32_t)lookup->slot_ids[m]);
        if (!row) continue;
        if (active_wd > 0.0f) {
            int cnt = (int)row->count;
            for (int j = 0; j < cnt; j++) row->vals[j] *= keep;
        }
        for (int k = 0; k < n_top; k++) {
            sparse_row_add(row, top_id[k], step * top_err[k], clip);
        }
    }
}

int pkm_save_sparse(const PkmMemory *pkm, FILE *fp) {
    const size_t nC = (size_t)PKM_SUBKEYS * PKM_SUB_DIM;
    int ok = 1;
    ok &= (fwrite(pkm->C1, sizeof(float), nC, fp) == nC);
    ok &= (fwrite(pkm->C2, sizeof(float), nC, fp) == nC);

    uint32_t nz = 0;
    for (uint32_t r = 0; r < pkm->n_rows; r++) {
        if (pkm->rows[r].count > 0) nz++;
    }
    ok &= (fwrite(&nz, sizeof(uint32_t), 1, fp) == 1);
    for (uint32_t r = 0; r < pkm->n_rows && ok; r++) {
        const PkmSparseRow *row = &pkm->rows[r];
        if (row->count == 0) continue;
        uint32_t sid = pkm->row_to_slot[r];
        uint16_t cnt = row->count;
        ok &= (fwrite(&sid,     sizeof(uint32_t), 1,   fp) == 1);
        ok &= (fwrite(&cnt,     sizeof(uint16_t), 1,   fp) == 1);
        ok &= (fwrite(row->ids, sizeof(uint16_t), cnt, fp) == cnt);
        ok &= (fwrite(row->vals, sizeof(float),   cnt, fp) == cnt);
    }
    return ok ? 0 : -1;
}

int pkm_load_sparse(PkmMemory *pkm, FILE *fp) {
    const size_t nC = (size_t)PKM_SUBKEYS * PKM_SUB_DIM;
    int ok = 1;
    ok &= (fread(pkm->C1, sizeof(float), nC, fp) == nC);
    ok &= (fread(pkm->C2, sizeof(float), nC, fp) == nC);

    pkm_reset_values(pkm);
    uint32_t nz = 0;
    ok &= (fread(&nz, sizeof(uint32_t), 1, fp) == 1);
    if (nz > (uint32_t)PKM_NUM_SLOTS) ok = 0;
    if (ok && nz > 0 && pkm_ensure_capacity(pkm, nz) != 0) ok = 0;
    for (uint32_t k = 0; k < nz && ok; k++) {
        uint32_t sid = 0;
        uint16_t cnt = 0;
        ok &= (fread(&sid, sizeof(uint32_t), 1, fp) == 1);
        ok &= (fread(&cnt, sizeof(uint16_t), 1, fp) == 1);
        if (sid >= (uint32_t)PKM_NUM_SLOTS || cnt > PKM_ROW_NNZ) { ok = 0; break; }
        PkmSparseRow *row = pkm_get_or_alloc_row(pkm, sid);
        if (!row) { ok = 0; break; }
        row->count = cnt;
        ok &= (fread(row->ids,  sizeof(uint16_t), cnt, fp) == cnt);
        ok &= (fread(row->vals, sizeof(float),    cnt, fp) == cnt);
    }
    return ok ? 0 : -1;
}

int pkm_load_legacy_v4(PkmMemory *pkm, FILE *fp) {
    const size_t nC = (size_t)PKM_SUBKEYS * PKM_SUB_DIM;
    const size_t V  = (size_t)pkm->cfg.d_out;
    int ok = 1;
    ok &= (fread(pkm->C1, sizeof(float), nC, fp) == nC);
    ok &= (fread(pkm->C2, sizeof(float), nC, fp) == nC);

    pkm_reset_values(pkm);
    uint32_t nz = 0;
    ok &= (fread(&nz, sizeof(uint32_t), 1, fp) == 1);
    if (nz > (uint32_t)PKM_NUM_SLOTS) ok = 0;
    if (ok && nz > 0 && pkm_ensure_capacity(pkm, nz) != 0) ok = 0;
    float *tmp = (nz > 0) ? (float *)malloc(V * sizeof(float)) : NULL;
    if (nz > 0 && !tmp) ok = 0;
    for (uint32_t k = 0; k < nz && ok; k++) {
        uint32_t sid = 0;
        ok &= (fread(&sid, sizeof(uint32_t), 1, fp) == 1);
        if (sid >= (uint32_t)PKM_NUM_SLOTS) { ok = 0; break; }
        ok &= (fread(tmp, sizeof(float), V, fp) == V);
        if (!ok) break;
        PkmSparseRow *row = pkm_get_or_alloc_row(pkm, sid);
        if (!row) { ok = 0; break; }
        for (size_t v = 0; v < V; v++) {
            if (fabsf(tmp[v]) > 1e-6f) {
                sparse_row_add(row, (uint16_t)v, tmp[v], pkm->cfg.val_clip);
            }
        }
    }
    free(tmp);
    return ok ? 0 : -1;
}
