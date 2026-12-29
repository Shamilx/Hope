#ifndef HOPE_PKM_H
#define HOPE_PKM_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>
#include "hope/common.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Pillar 2 (Pathway A): 65,536-Slot Product-Key Extreme Sparse Memory
 *                       with Sparse Top-32 Logit Rows (HOPE v0.6)
 *
 *   N = 256 x 256 = 65,536 logical slots
 *   K = 8 active slots per query (0.0122% sparsity)
 *   Fixed deterministic unit-norm sub-keys C1, C2 in R^{256 x 32} (zero key drift)
 *   Zero-interference NLMS sparse update on ONLY the K winning slots
 *   Sparse-row pool: each active slot stores at most PKM_ROW_NNZ (32) (tok_id, val)
 *   pairs (~196 bytes/slot instead of 64 KB at V=16,384 -> 320x less RAM & 500x faster).
 */

#define PKM_SUBKEYS   256
#define PKM_NUM_SLOTS (PKM_SUBKEYS * PKM_SUBKEYS) /* 65,536 */
#define PKM_SUB_DIM   32
#define PKM_Q_DIM     (2 * PKM_SUB_DIM)           /* 64 */
#define PKM_TOPM      16                          /* Top-16 per half -> 256 candidates */
#define PKM_TOP_K     8                           /* Top-8 winning slots */
#define PKM_ROW_NNZ   32                          /* Max non-zero logit entries per slot */

typedef struct {
    int   d_out;
    float tau;          /* Softmax temperature over top-K (default 0.05f) */
    float val_clip;     /* Value clamp [-val_clip, +val_clip] (default 12.0f) */
} PkmConfig;

typedef struct {
    float    vals[PKM_ROW_NNZ];
    uint16_t ids[PKM_ROW_NNZ];
    uint16_t count;
    uint16_t _pad;
} PkmSparseRow;

typedef struct {
    PkmConfig     cfg;
    float        *C1;          /* [256 * 32] fixed unit-norm sub-keys */
    float        *C2;          /* [256 * 32] fixed unit-norm sub-keys */
    int32_t      *slot_to_row; /* [65536] -1 if slot is untouched (zero), else index into rows */
    uint32_t     *row_to_slot; /* [row_cap] slot_id for each allocated row */
    PkmSparseRow *rows;        /* [row_cap] dynamically allocated sparse-logit rows */
    uint32_t      n_rows;      /* number of active allocated rows */
    uint32_t      row_cap;     /* current row pool capacity */
} PkmMemory;

/* Per-query lookup result used for immediate sparse update */
typedef struct {
    int   slot_ids[PKM_TOP_K];
    float weights[PKM_TOP_K];
} PkmLookup;

int  pkm_init(PkmMemory *pkm, const PkmConfig *cfg, uint64_t key_seed);
void pkm_reset_values(PkmMemory *pkm);
void pkm_free(PkmMemory *pkm);

/* 2-stage lookup: computes y_out[0..d_out-1] and fills `lookup` with top-K slots & weights */
void pkm_query(const PkmMemory *pkm, const float *q64, float *y_out, PkmLookup *lookup);

/*
 * Zero-interference NLMS sparse update on ONLY the K winning slots:
 *   V[slot][v] = clip((1 - active_wd) * V[slot][v] + (lr / (sum(w^2) + 1e-6)) * w * err[v])
 * For d_out > PKM_ROW_NNZ, updates target + top competing non-zero error tokens cleanly.
 * ZERO decay on inactive 65,528 slots.
 */
void pkm_update_sparse(PkmMemory *pkm, const PkmLookup *lookup,
                       const float *err_out, float lr, float active_wd);

/* Direct sparse entry setter for tests/diagnostics (allocates slot on first touch) */
int  pkm_slot_set_val(PkmMemory *pkm, uint32_t slot_id, uint16_t out_idx, float val);

/* Compact sparse-row checkpoint serialization (HOPECOR6) */
int  pkm_save_sparse(const PkmMemory *pkm, FILE *fp);
int  pkm_load_sparse(PkmMemory *pkm, FILE *fp);

/* Backward-compatible loader for HOPECOR4 dense-row sparse PKM blocks */
int  pkm_load_legacy_v4(PkmMemory *pkm, FILE *fp);

#ifdef __cplusplus
}
#endif

#endif /* HOPE_PKM_H */
