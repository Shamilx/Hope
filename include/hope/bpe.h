#ifndef HOPE_BPE_H
#define HOPE_BPE_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Pure C11 Byte-Level BPE Tokenizer v4
 *   Mode 1 (Legacy Hope BPE): 256 byte tokens + learned merges (V <= 32,768)
 *   Mode 2 (GPT-2 / SmolLM2 Byte-BPE): V <= 65,535, magic = -2
 *   Mode 3 (Qwen2 / Qwen3 Byte-BPE): V <= 262,144 (uint32_t IDs, e.g. V = 151,936),
 *           exact Qwen2 pre-tokenizer regex, <think>/</think>/<|im_start|>/<|im_end|>, magic = -3
 */

#define BPE_BASE_VOCAB     256
#define BPE_MAX_MERGES     262144
#define BPE_MAX_VOCAB      262144
#define BPE_VOCAB_SIZE     384
#define BPE_HASH_SIZE      1048576  /* Power of 2 > 4 * 151387 (Qwen3 merges) */
#define BPE_MAX_SPECIAL    32

typedef struct {
    uint32_t left;
    uint32_t right;
} BpeMerge;

typedef struct {
    uint32_t id;
    uint16_t len;
    char     str[32];
} BpeSpecial;

typedef struct {
    int       num_merges;
    int       vocab_size;
    int       merges_cap;
    int       ht_size;
    BpeMerge *merges;
    uint32_t *merge_out;  /* NULL in legacy mode (id = 256 + rank); explicit out ID in GPT-2/Qwen mode */
    /* Fast pair-lookup cache: key = ((uint64_t)left<<32)|right + 1, val = merge_rank */
    uint64_t *ht_keys;
    int32_t  *ht_rank;

    /* Optional GPT-2 / SmolLM2 / Qwen3 external vocab tables */
    bool       is_gpt2_bpe;
    bool       is_qwen2_pre; /* True for Qwen2/Qwen3 pre-tokenizer regex */
    uint32_t   bos_id;
    uint32_t   eos_id;
    uint32_t   byte_to_id[256];
    uint32_t  *tok_off;
    uint16_t  *tok_len;
    uint8_t   *tok_bytes;
    uint32_t   tok_bytes_len;
    int        n_special;
    BpeSpecial special[BPE_MAX_SPECIAL];
} BpeTokenizer;

void   bpe_init(BpeTokenizer *tok);
void   bpe_free(BpeTokenizer *tok);
int    bpe_train(BpeTokenizer *tok, const uint8_t *corpus, size_t corpus_len, int target_vocab);

/* Load external GPT-2 / Qwen3 Byte-BPE tables (V up to 262,144) directly in C11 */
int    bpe_init_gpt2_u32(BpeTokenizer *tok, int vocab_size, int num_merges,
                         uint32_t bos_id, uint32_t eos_id, bool is_qwen2_pre,
                         const uint32_t byte_to_id[256],
                         const uint32_t *merge_l, const uint32_t *merge_r, const uint32_t *merge_out,
                         const uint32_t *tok_off, const uint16_t *tok_len,
                         const uint8_t *tok_bytes, uint32_t tok_bytes_len,
                         int n_special, const BpeSpecial *specials);

/* Backward-compatible uint16_t loader for SmolLM2 V=49,152 */
int    bpe_init_gpt2(BpeTokenizer *tok, int vocab_size, int num_merges,
                     uint16_t bos_id, uint16_t eos_id,
                     const uint16_t byte_to_id[256],
                     const uint16_t *merge_l, const uint16_t *merge_r, const uint16_t *merge_out,
                     const uint32_t *tok_off, const uint16_t *tok_len,
                     const uint8_t *tok_bytes, uint32_t tok_bytes_len,
                     int n_special, const BpeSpecial *specials);

/* Primary uint32_t encode/decode (supports V = 151,936 Qwen3 AND all legacy models) */
size_t bpe_encode_u32(const BpeTokenizer *tok, const uint8_t *text, size_t text_len,
                      uint32_t *out_ids, size_t max_out);
size_t bpe_decode_u32(const BpeTokenizer *tok, const uint32_t *ids, size_t num_ids,
                      uint8_t *out_bytes, size_t max_out);

/* Backward-compatible uint16_t wrappers (for V <= 65,535 tests/scripts) */
size_t bpe_encode(const BpeTokenizer *tok, const uint8_t *text, size_t text_len,
                  uint16_t *out_ids, size_t max_out);
size_t bpe_decode(const BpeTokenizer *tok, const uint16_t *ids, size_t num_ids,
                  uint8_t *out_bytes, size_t max_out);

int    bpe_save(const BpeTokenizer *tok, FILE *fp);
int    bpe_load(BpeTokenizer *tok, FILE *fp);

#ifdef __cplusplus
}
#endif

#endif /* HOPE_BPE_H */
