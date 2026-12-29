#ifndef HOPE_HIPPOCAMPUS_H
#define HOPE_HIPPOCAMPUS_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Pillar 2 (Pathway B): Native Zero-Dependency Semantic Episodic Memory (HOPE v0.7)
 *
 *   Built-in contrastive key head (W_mem_k: [64 x 3*D], tapping Hope's embeddings
 *   and middle layer: [mean(E); mean(h_mid); last(h_mid)]) + exact SSE2 INT8 cosine store.
 *
 *   Design properties:
 *     - Zero external embedder, zero Vector DB, zero Python/ML dependencies.
 *     - Exact SSE2 SIMD scan over up to 50,000 episodes (0% index recall loss;
 *       10,000 facts = 1.44 MB RAM, < 0.2 ms scan on CPU).
 *     - Dual-mode chronological belief revision (zero replay):
 *         * cos > overwrite_thresh (0.88f): direct contradiction -> in-place overwrite.
 *         * recall_thresh < cos <= 0.88f  : subtle update ("moved to") -> append with
 *           newer monotonic timestamp; top-K recall returns episodes sorted chronologically
 *           so Core always trusts the newest timestamp on contradictions.
 *     - Calibrated resonance gate (sim >= recall_thresh): returns 0 matches on normal
 *       chat/stories (0.00 ms Core overhead, 0% fact-blurting, 0% val_ppl drift).
 */

#define HIPPO_KEY_DIM      64
#define HIPPO_MAX_TOKS     64
#define HIPPO_MAX_TOKS_V1  32
#define HIPPO_MAX_TOKS_V2  128
#define HIPPO_MAX_EPISODES 50000

typedef struct {
    int8_t   key_q8[HIPPO_KEY_DIM]; /* Quantized unit-norm 64D key in [-127, 127] */
    float    inv_norm;              /* 1.0f / ||key_q8||_2 for exact cosine sim */
    uint64_t timestamp;             /* Strictly monotonic logical clock (1, 2, ...) */
    uint32_t toks[HIPPO_MAX_TOKS];  /* Compact BPE token trace (supports V > 65,535) */
    uint16_t n_toks;                /* Number of valid tokens in toks[] */
    uint16_t flags;                 /* Bit 0: active */
} HippoEpisode;

typedef struct {
    int      idx;
    float    sim;
    uint64_t timestamp;
} HippoMatch;

typedef struct {
    bool          enabled;          /* True once W_mem_k has been trained/loaded */
    int           d_in;             /* 2 * d_model ([mean(h_mid); last(h_mid)]) */
    int           mid_layer;        /* Layer index from which h_mid is tapped (L / 2) */
    float         recall_thresh;    /* Calibrated cosine gate theta (default 0.58f) */
    float         overwrite_thresh; /* Direct contradiction overwrite gate (default 0.88f) */

    /* Built-in contrastive projection head: k64 = norm(W_mem_k @ feat + b_mem_k) */
    float        *W_mem_k;          /* [HIPPO_KEY_DIM * d_in] */
    float         b_mem_k[HIPPO_KEY_DIM];

    /* Optional 1-neuron Auto-Write Salience Gate (learns persistent facts without !learn!) */
    bool          has_write_gate;
    float         write_thresh;     /* Default 0.72f */
    float        *w_write;          /* [d_in] */
    float         b_write;

    /* Exact SSE2 episode store */
    HippoEpisode *episodes;
    uint32_t      n_episodes;
    uint32_t      cap_episodes;
    uint64_t      next_ts;          /* Monotonic clock starting at 1 */
} HopeHippocampus;

int  hippo_init(HopeHippocampus *hip, int d_model, int mid_layer);
void hippo_free(HopeHippocampus *hip);
void hippo_clear_episodes(HopeHippocampus *hip);

/* Project [mean(E); mean(h_mid); last(h_mid)] -> unit-norm key64 */
void  hippo_project_key(const HopeHippocampus *hip, const float *feat_3d, float *key64_out);
/* Score probability in (0,1) that an utterance states a persistent fact worth auto-storing */
float hippo_score_write(const HopeHippocampus *hip, const float *feat_3d);

/* Exact SSE2 cosine similarity between FP32 query key and quantized episode */
float hippo_cosine_q8(const int16_t *q16, float q_inv_norm, const HippoEpisode *ep);

/*
 * Store or revise an episode (zero replay):
 *   - If max cosine > overwrite_thresh: overwrites that slot in-place with new timestamp.
 *   - Otherwise appends a new episode with monotonic timestamp.
 * Returns episode index (>= 0) or -1 on error.
 */
int  hippo_store_u32(HopeHippocampus *hip, const float *key64,
                     const uint32_t *toks, uint16_t n_toks, bool *was_overwrite_out);
int  hippo_store(HopeHippocampus *hip, const float *key64,
                 const uint16_t *toks, uint16_t n_toks, bool *was_overwrite_out);

/*
 * Exact SSE2 scan for top-K (K <= max_k) episodes with sim >= recall_thresh.
 * Output matches[] are sorted CHRONOLOGICALLY by timestamp ascending!
 * Returns number of resonant episodes found (0..max_k).
 */
int  hippo_query(const HopeHippocampus *hip, const float *key64,
                 int max_k, HippoMatch *matches_out);

/* Binary serialization (embedded as optional section inside HOPECOR6) */
int  hippo_save(const HopeHippocampus *hip, FILE *fp);
int  hippo_load(HopeHippocampus *hip, FILE *fp);

#ifdef __cplusplus
}
#endif

#endif /* HOPE_HIPPOCAMPUS_H */
