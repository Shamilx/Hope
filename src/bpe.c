#include "hope/bpe.h"

#include <stdlib.h>
#include <string.h>

/*
 * Pure C11 Byte-Level BPE v4:
 *   - Legacy Hope BPE (V <= 32,768)
 *   - SmolLM2 GPT-2 Byte-BPE (V = 49,152, magic = -2)
 *   - Qwen2 / Qwen3 Byte-BPE (V = 151,936, uint32_t IDs, Qwen2 regex pre-tokenizer, magic = -3)
 */

static inline int is_word_byte(uint8_t c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')
        || (c >= '0' && c <= '9') || c == '_' || c >= 128;
}

static size_t next_piece_end(const uint8_t *s, size_t pos, size_t len) {
    uint8_t c = s[pos];
    if (c == '\n' || c == '\r') return pos + 1;

    if (c == ' ') {
        if (pos + 1 < len && s[pos + 1] == ' ') {
            size_t e = pos + 2;
            while (e < len && s[e] == ' ' && (e - pos) < 16) e++;
            return e;
        }
        if (pos + 1 < len && is_word_byte(s[pos + 1])) {
            size_t e = pos + 2;
            while (e < len && is_word_byte(s[e]) && (e - pos) < 32) e++;
            return e;
        }
        return pos + 1;
    }

    if (is_word_byte(c)) {
        size_t e = pos + 1;
        while (e < len && is_word_byte(s[e]) && (e - pos) < 32) e++;
        return e;
    }

    return pos + 1;
}

static inline uint32_t hash_u32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}

static inline uint32_t hash_u64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return (uint32_t)x;
}

static int bpe_rebuild_index(BpeTokenizer *tok) {
    free(tok->ht_keys);
    free(tok->ht_rank);
    tok->ht_keys = NULL;
    tok->ht_rank = NULL;
    tok->ht_size = 0;

    if (tok->num_merges <= 0) return 0;
    int sz = 256;
    while (sz < tok->num_merges * 4 && sz < BPE_HASH_SIZE) sz *= 2;
    tok->ht_keys = (uint64_t *)calloc((size_t)sz, sizeof(uint64_t));
    tok->ht_rank = (int32_t *)malloc((size_t)sz * sizeof(int32_t));
    if (!tok->ht_keys || !tok->ht_rank) {
        free(tok->ht_keys); free(tok->ht_rank);
        tok->ht_keys = NULL; tok->ht_rank = NULL;
        return -1;
    }
    tok->ht_size = sz;
    for (int i = 0; i < sz; i++) tok->ht_rank[i] = -1;

    const uint32_t mask = (uint32_t)(sz - 1);
    for (int m = 0; m < tok->num_merges; m++) {
        uint64_t key = (((uint64_t)tok->merges[m].left << 32) | (uint64_t)tok->merges[m].right) + 1ULL;
        uint32_t slot = hash_u64(key) & mask;
        while (tok->ht_rank[slot] >= 0) {
            slot = (slot + 1U) & mask;
        }
        tok->ht_keys[slot] = key;
        tok->ht_rank[slot] = (int32_t)m;
    }
    return 0;
}

static inline int bpe_lookup_rank(const BpeTokenizer *tok, uint32_t l, uint32_t r) {
    if (!tok->ht_keys || tok->ht_size <= 0) return -1;
    const uint32_t mask = (uint32_t)(tok->ht_size - 1);
    uint64_t key = (((uint64_t)l << 32) | (uint64_t)r) + 1ULL;
    uint32_t slot = hash_u64(key) & mask;
    while (tok->ht_rank[slot] >= 0) {
        if (tok->ht_keys[slot] == key) return (int)tok->ht_rank[slot];
        slot = (slot + 1U) & mask;
    }
    return -1;
}

void bpe_init(BpeTokenizer *tok) {
    memset(tok, 0, sizeof(*tok));
    tok->vocab_size = BPE_BASE_VOCAB;
}

void bpe_free(BpeTokenizer *tok) {
    free(tok->merges);
    free(tok->merge_out);
    free(tok->ht_keys);
    free(tok->ht_rank);
    free(tok->tok_off);
    free(tok->tok_len);
    free(tok->tok_bytes);
    memset(tok, 0, sizeof(*tok));
}

int bpe_init_gpt2_u32(BpeTokenizer *tok, int vocab_size, int num_merges,
                      uint32_t bos_id, uint32_t eos_id, bool is_qwen2_pre,
                      const uint32_t byte_to_id[256],
                      const uint32_t *merge_l, const uint32_t *merge_r, const uint32_t *merge_out,
                      const uint32_t *tok_off, const uint16_t *tok_len,
                      const uint8_t *tok_bytes, uint32_t tok_bytes_len,
                      int n_special, const BpeSpecial *specials) {
    bpe_free(tok);
    bpe_init(tok);
    if (vocab_size <= 0 || vocab_size > BPE_MAX_VOCAB || num_merges < 0 || num_merges > BPE_MAX_MERGES) {
        return -1;
    }
    tok->is_gpt2_bpe   = true;
    tok->is_qwen2_pre  = is_qwen2_pre;
    tok->vocab_size    = vocab_size;
    tok->num_merges    = num_merges;
    tok->merges_cap    = num_merges;
    tok->bos_id        = bos_id;
    tok->eos_id        = eos_id;
    tok->tok_bytes_len = tok_bytes_len;
    memcpy(tok->byte_to_id, byte_to_id, 256 * sizeof(uint32_t));

    if (n_special > BPE_MAX_SPECIAL) n_special = BPE_MAX_SPECIAL;
    tok->n_special = n_special;
    if (n_special > 0 && specials) {
        memcpy(tok->special, specials, (size_t)n_special * sizeof(BpeSpecial));
    }

    tok->merges    = (BpeMerge *)malloc((size_t)(num_merges > 0 ? num_merges : 1) * sizeof(BpeMerge));
    tok->merge_out = (uint32_t *)malloc((size_t)(num_merges > 0 ? num_merges : 1) * sizeof(uint32_t));
    tok->tok_off   = (uint32_t *)malloc((size_t)vocab_size * sizeof(uint32_t));
    tok->tok_len   = (uint16_t *)malloc((size_t)vocab_size * sizeof(uint16_t));
    tok->tok_bytes = (uint8_t *)malloc((size_t)(tok_bytes_len > 0 ? tok_bytes_len : 1));
    if (!tok->merges || !tok->merge_out || !tok->tok_off || !tok->tok_len || !tok->tok_bytes) {
        bpe_free(tok);
        return -1;
    }
    for (int m = 0; m < num_merges; m++) {
        tok->merges[m].left  = merge_l[m];
        tok->merges[m].right = merge_r[m];
        tok->merge_out[m]    = merge_out[m];
    }
    memcpy(tok->tok_off, tok_off, (size_t)vocab_size * sizeof(uint32_t));
    memcpy(tok->tok_len, tok_len, (size_t)vocab_size * sizeof(uint16_t));
    if (tok_bytes_len > 0) memcpy(tok->tok_bytes, tok_bytes, tok_bytes_len);

    if (bpe_rebuild_index(tok) != 0) {
        bpe_free(tok);
        return -1;
    }
    return 0;
}

int bpe_init_gpt2(BpeTokenizer *tok, int vocab_size, int num_merges,
                  uint16_t bos_id, uint16_t eos_id,
                  const uint16_t byte_to_id[256],
                  const uint16_t *merge_l, const uint16_t *merge_r, const uint16_t *merge_out,
                  const uint32_t *tok_off, const uint16_t *tok_len,
                  const uint8_t *tok_bytes, uint32_t tok_bytes_len,
                  int n_special, const BpeSpecial *specials) {
    if (num_merges < 0 || num_merges > 65535) return -1;
    uint32_t b2id32[256];
    for (int i = 0; i < 256; i++) b2id32[i] = (uint32_t)byte_to_id[i];
    uint32_t *ml32 = (uint32_t *)malloc((size_t)(num_merges > 0 ? num_merges : 1) * sizeof(uint32_t));
    uint32_t *mr32 = (uint32_t *)malloc((size_t)(num_merges > 0 ? num_merges : 1) * sizeof(uint32_t));
    uint32_t *mo32 = (uint32_t *)malloc((size_t)(num_merges > 0 ? num_merges : 1) * sizeof(uint32_t));
    if (!ml32 || !mr32 || !mo32) {
        free(ml32); free(mr32); free(mo32);
        return -1;
    }
    for (int m = 0; m < num_merges; m++) {
        ml32[m] = (uint32_t)merge_l[m];
        mr32[m] = (uint32_t)merge_r[m];
        mo32[m] = (uint32_t)merge_out[m];
    }
    int rc = bpe_init_gpt2_u32(tok, vocab_size, num_merges, (uint32_t)bos_id, (uint32_t)eos_id,
                               false, b2id32, ml32, mr32, mo32, tok_off, tok_len,
                               tok_bytes, tok_bytes_len, n_special, specials);
    free(ml32); free(mr32); free(mo32);
    return rc;
}

/* Word table entry for fast legacy BPE training (V <= 32768) */
typedef struct {
    uint64_t hash;
    uint32_t freq;
    uint16_t len;
    uint16_t syms[32];
} WordEntry;

static uint64_t fnv1a_bytes(const uint8_t *p, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h ? h : 1ULL;
}

#define PAIR_HT_SIZE 1048576U

int bpe_train(BpeTokenizer *tok, const uint8_t *corpus, size_t corpus_len, int target_vocab) {
    bpe_init(tok);
    if (!corpus || corpus_len < 2) return 0;
    if (target_vocab > 65535) target_vocab = 65535;
    if (target_vocab <= BPE_BASE_VOCAB) return 0;

    int max_merges = target_vocab - BPE_BASE_VOCAB;
    tok->merges = (BpeMerge *)calloc((size_t)max_merges, sizeof(BpeMerge));
    if (!tok->merges) return -1;
    tok->merges_cap = max_merges;

    size_t wt_cap = 65536;
    WordEntry *wt = (WordEntry *)calloc(wt_cap, sizeof(WordEntry));
    size_t wt_used = 0;
    if (!wt) return -1;

    size_t pos = 0;
    while (pos < corpus_len) {
        size_t end = next_piece_end(corpus, pos, corpus_len);
        size_t plen = end - pos;
        if (plen >= 2 && plen <= 32) {
            if (wt_used * 2 >= wt_cap) {
                size_t new_cap = wt_cap * 2;
                WordEntry *nwt = (WordEntry *)calloc(new_cap, sizeof(WordEntry));
                if (!nwt) { free(wt); return -1; }
                size_t nmask = new_cap - 1;
                for (size_t i = 0; i < wt_cap; i++) {
                    if (wt[i].freq > 0) {
                        size_t s = (size_t)wt[i].hash & nmask;
                        while (nwt[s].freq > 0) s = (s + 1) & nmask;
                        nwt[s] = wt[i];
                    }
                }
                free(wt);
                wt = nwt;
                wt_cap = new_cap;
            }
            uint64_t h = fnv1a_bytes(corpus + pos, plen);
            size_t mask = wt_cap - 1;
            size_t s = (size_t)h & mask;
            while (wt[s].freq > 0) {
                if (wt[s].hash == h && wt[s].len == (uint16_t)plen) {
                    int eq = 1;
                    for (size_t k = 0; k < plen; k++) {
                        if (wt[s].syms[k] != (uint16_t)corpus[pos + k]) { eq = 0; break; }
                    }
                    if (eq) { wt[s].freq++; break; }
                }
                s = (s + 1) & mask;
            }
            if (wt[s].freq == 0) {
                wt[s].hash = h;
                wt[s].freq = 1;
                wt[s].len  = (uint16_t)plen;
                for (size_t k = 0; k < plen; k++) wt[s].syms[k] = (uint16_t)corpus[pos + k];
                wt_used++;
            }
        }
        pos = end;
    }

    WordEntry *words = (WordEntry *)malloc((wt_used > 0 ? wt_used : 1) * sizeof(WordEntry));
    if (!words) { free(wt); return -1; }
    size_t n_words = 0;
    for (size_t i = 0; i < wt_cap; i++) {
        if (wt[i].freq > 0) words[n_words++] = wt[i];
    }
    free(wt);

    uint32_t *p_keys  = (uint32_t *)calloc(PAIR_HT_SIZE, sizeof(uint32_t));
    uint64_t *p_cnts  = (uint64_t *)calloc(PAIR_HT_SIZE, sizeof(uint64_t));
    uint32_t *touched = (uint32_t *)malloc(PAIR_HT_SIZE * sizeof(uint32_t));
    if (!p_keys || !p_cnts || !touched) {
        free(words); free(p_keys); free(p_cnts); free(touched);
        return -1;
    }

    const uint32_t pmask = PAIR_HT_SIZE - 1U;

    for (int m = 0; m < max_merges; m++) {
        uint32_t n_touched = 0;
        for (size_t wi = 0; wi < n_words; wi++) {
            uint16_t wlen = words[wi].len;
            if (wlen < 2) continue;
            uint64_t wf = (uint64_t)words[wi].freq;
            const uint16_t *syms = words[wi].syms;
            for (uint16_t k = 0; k + 1 < wlen; k++) {
                uint32_t key = (((uint32_t)syms[k] << 16) | (uint32_t)syms[k + 1]) + 1U;
                uint32_t slot = hash_u32(key) & pmask;
                while (p_keys[slot] != 0 && p_keys[slot] != key) slot = (slot + 1U) & pmask;
                if (p_keys[slot] == 0) {
                    if (n_touched >= PAIR_HT_SIZE - 16U) break;
                    p_keys[slot] = key;
                    p_cnts[slot] = wf;
                    touched[n_touched++] = slot;
                } else {
                    p_cnts[slot] += wf;
                }
            }
        }

        uint64_t best_cnt = 0;
        uint32_t best_key = 0;
        for (uint32_t ti = 0; ti < n_touched; ti++) {
            uint32_t slot = touched[ti];
            uint64_t c = p_cnts[slot];
            uint32_t k = p_keys[slot];
            if (c > best_cnt || (c == best_cnt && c > 0 && k < best_key)) {
                best_cnt = c;
                best_key = k;
            }
            p_keys[slot] = 0;
            p_cnts[slot] = 0;
        }
        if (best_cnt < 2) break;

        uint32_t raw_pair = best_key - 1U;
        uint16_t best_l = (uint16_t)(raw_pair >> 16);
        uint16_t best_r = (uint16_t)(raw_pair & 0xFFFFU);
        uint16_t new_id = (uint16_t)(BPE_BASE_VOCAB + m);

        tok->merges[m].left  = (uint32_t)best_l;
        tok->merges[m].right = (uint32_t)best_r;
        tok->num_merges = m + 1;
        tok->vocab_size = BPE_BASE_VOCAB + m + 1;

        for (size_t wi = 0; wi < n_words; wi++) {
            uint16_t wlen = words[wi].len;
            if (wlen < 2) continue;
            uint16_t *syms = words[wi].syms;
            uint16_t w = 0;
            for (uint16_t k = 0; k < wlen; ) {
                if (k + 1 < wlen && syms[k] == best_l && syms[k + 1] == best_r) {
                    syms[w++] = new_id;
                    k += 2;
                } else {
                    syms[w++] = syms[k++];
                }
            }
            words[wi].len = w;
        }
    }

    free(words);
    free(p_keys);
    free(p_cnts);
    free(touched);
    if (bpe_rebuild_index(tok) != 0) return -1;
    return 0;
}

static inline int is_ascii_letter(uint8_t c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c >= 128;
}
static inline int is_ascii_digit(uint8_t c) { return (c >= '0' && c <= '9'); }
static inline int is_ascii_space(uint8_t c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}
static inline uint8_t ascii_lower(uint8_t c) {
    return (c >= 'A' && c <= 'Z') ? (uint8_t)(c + 32) : c;
}

static size_t next_gpt2_piece_end(const uint8_t *s, size_t pos, size_t len, bool is_qwen2) {
    uint8_t c = s[pos];
    /* Individual digits */
    if (is_ascii_digit(c)) return pos + 1;

    /* Contractions: 's, 't, 're, 've, 'm, 'll, 'd (case-insensitive in Qwen2/Qwen3) */
    if (c == '\'' && pos + 1 < len) {
        uint8_t n1 = is_qwen2 ? ascii_lower(s[pos + 1]) : s[pos + 1];
        if (n1 == 's' || n1 == 't' || n1 == 'm' || n1 == 'd') return pos + 2;
        if (pos + 2 < len) {
            uint8_t n2 = is_qwen2 ? ascii_lower(s[pos + 2]) : s[pos + 2];
            if ((n1 == 'r' && n2 == 'e') || (n1 == 'v' && n2 == 'e') || (n1 == 'l' && n2 == 'l')) {
                return pos + 3;
            }
        }
    }

    /* Letters: [^\r\n\p{L}\p{N}]?+\p{L}+ in Qwen2, or ' '?\p{L}+ in GPT-2/SmolLM2 */
    if (is_ascii_letter(c)) {
        size_t e = pos + 1;
        while (e < len && is_ascii_letter(s[e]) && (e - pos) < 128) e++;
        return e;
    }
    if (is_qwen2) {
        if (c != '\r' && c != '\n' && pos + 1 < len && is_ascii_letter(s[pos + 1])) {
            size_t e = pos + 2;
            while (e < len && is_ascii_letter(s[e]) && (e - pos) < 128) e++;
            return e;
        }
    } else if (c == ' ' && pos + 1 < len && is_ascii_letter(s[pos + 1])) {
        size_t e = pos + 2;
        while (e < len && is_ascii_letter(s[e]) && (e - pos) < 128) e++;
        return e;
    }

    /* Punctuation:  ?[^\s\p{L}\p{N}]+[\r\n]* */
    if (!is_ascii_space(c) && !is_ascii_letter(c) && !is_ascii_digit(c)) {
        size_t e = pos + 1;
        while (e < len && !is_ascii_space(s[e]) && !is_ascii_letter(s[e]) &&
               !is_ascii_digit(s[e]) && (e - pos) < 128) e++;
        if (is_qwen2) {
            while (e < len && (s[e] == '\r' || s[e] == '\n') && (e - pos) < 128) e++;
        }
        return e;
    }
    if (c == ' ' && pos + 1 < len && !is_ascii_space(s[pos + 1]) &&
        !is_ascii_letter(s[pos + 1]) && !is_ascii_digit(s[pos + 1])) {
        size_t e = pos + 2;
        while (e < len && !is_ascii_space(s[e]) && !is_ascii_letter(s[e]) &&
               !is_ascii_digit(s[e]) && (e - pos) < 128) e++;
        if (is_qwen2) {
            while (e < len && (s[e] == '\r' || s[e] == '\n') && (e - pos) < 128) e++;
        }
        return e;
    }

    /* Newlines: \s*[\r\n]+ in Qwen2 */
    if (is_qwen2 && (c == '\r' || c == '\n')) {
        size_t e = pos + 1;
        while (e < len && (s[e] == '\r' || s[e] == '\n') && (e - pos) < 128) e++;
        return e;
    }

    /* Whitespace run: \s+(?!\S)|\s+ */
    if (is_ascii_space(c)) {
        size_t e = pos + 1;
        while (e < len && is_ascii_space(s[e]) && (e - pos) < 128) {
            if (is_qwen2 && (s[e] == '\r' || s[e] == '\n')) {
                e++;
                while (e < len && (s[e] == '\r' || s[e] == '\n') && (e - pos) < 128) e++;
                return e;
            }
            e++;
        }
        if (e < len && !is_ascii_space(s[e]) && !is_ascii_digit(s[e]) && (e - pos) > 1 && s[e - 1] == ' ') {
            e--;
        }
        return e;
    }
    return pos + 1;
}

size_t bpe_encode_u32(const BpeTokenizer *tok, const uint8_t *text, size_t text_len,
                      uint32_t *out_ids, size_t max_out) {
    if (!text || text_len == 0 || !out_ids || max_out == 0) return 0;

    size_t out_n = 0;
    size_t pos = 0;
    uint32_t syms[160];

    while (pos < text_len && out_n < max_out) {
        if (tok->is_gpt2_bpe && tok->n_special > 0 && text[pos] == '<') {
            int matched = 0;
            for (int si = 0; si < tok->n_special; si++) {
                uint16_t sl = tok->special[si].len;
                if (sl > 0 && pos + sl <= text_len &&
                    memcmp(text + pos, tok->special[si].str, sl) == 0) {
                    out_ids[out_n++] = tok->special[si].id;
                    pos += sl;
                    matched = 1;
                    break;
                }
            }
            if (matched) continue;
        }

        size_t end = tok->is_gpt2_bpe
                   ? next_gpt2_piece_end(text, pos, text_len, tok->is_qwen2_pre)
                   : next_piece_end(text, pos, text_len);
        if (tok->is_gpt2_bpe && tok->n_special > 0) {
            for (size_t scan = pos + 1; scan < end; scan++) {
                if (text[scan] == '<') {
                    for (int si = 0; si < tok->n_special; si++) {
                        uint16_t sl = tok->special[si].len;
                        if (sl > 0 && scan + sl <= text_len &&
                            memcmp(text + scan, tok->special[si].str, sl) == 0) {
                            end = scan;
                            break;
                        }
                    }
                    if (end == scan) break;
                }
            }
        }
        size_t plen = end - pos;
        if (plen > 160) { end = pos + 160; plen = 160; }

        if (plen == 1 || tok->num_merges == 0) {
            for (size_t k = 0; k < plen && out_n < max_out; k++) {
                uint8_t b = text[pos + k];
                out_ids[out_n++] = tok->is_gpt2_bpe ? tok->byte_to_id[b] : (uint32_t)b;
            }
            pos = end;
            continue;
        }

        for (size_t k = 0; k < plen; k++) {
            uint8_t b = text[pos + k];
            syms[k] = tok->is_gpt2_bpe ? tok->byte_to_id[b] : (uint32_t)b;
        }
        size_t n = plen;

        while (n >= 2) {
            int best_rank = 0x7FFFFFFF;
            size_t best_pos = 0;
            for (size_t k = 0; k + 1 < n; k++) {
                int rk = bpe_lookup_rank(tok, syms[k], syms[k + 1]);
                if (rk >= 0 && rk < best_rank) {
                    best_rank = rk;
                    best_pos = k;
                }
            }
            if (best_rank == 0x7FFFFFFF) break;

            uint32_t nid = tok->merge_out ? tok->merge_out[best_rank]
                                          : (uint32_t)(BPE_BASE_VOCAB + best_rank);
            uint32_t bl  = tok->merges[best_rank].left;
            uint32_t br  = tok->merges[best_rank].right;
            size_t w = 0;
            for (size_t k = 0; k < n; ) {
                if (k >= best_pos && k + 1 < n && syms[k] == bl && syms[k + 1] == br) {
                    syms[w++] = nid;
                    k += 2;
                } else {
                    syms[w++] = syms[k++];
                }
            }
            n = w;
        }

        for (size_t k = 0; k < n && out_n < max_out; k++) {
            out_ids[out_n++] = syms[k];
        }
        pos = end;
    }

    return out_n;
}

size_t bpe_decode_u32(const BpeTokenizer *tok, const uint32_t *ids, size_t num_ids,
                      uint8_t *out_bytes, size_t max_out) {
    if (!ids || !out_bytes || max_out == 0) return 0;
    size_t w = 0;

    if (tok->is_gpt2_bpe && tok->tok_off && tok->tok_len && tok->tok_bytes) {
        for (size_t i = 0; i < num_ids && w < max_out; i++) {
            uint32_t id = ids[i];
            if ((int)id >= tok->vocab_size) continue;
            uint16_t len = tok->tok_len[id];
            uint32_t off = tok->tok_off[id];
            if (off + len <= tok->tok_bytes_len) {
                size_t cp = (w + len <= max_out) ? (size_t)len : (max_out - w);
                memcpy(out_bytes + w, tok->tok_bytes + off, cp);
                w += cp;
            }
        }
        return w;
    }

    uint32_t stack[512];
    for (size_t i = 0; i < num_ids && w < max_out; i++) {
        int sp = 0;
        stack[sp++] = ids[i];
        while (sp > 0 && w < max_out) {
            uint32_t cur = stack[--sp];
            if (cur < BPE_BASE_VOCAB) {
                out_bytes[w++] = (uint8_t)cur;
            } else {
                int m = (int)cur - BPE_BASE_VOCAB;
                if (m >= 0 && m < tok->num_merges && sp + 2 <= 512) {
                    stack[sp++] = tok->merges[m].right;
                    stack[sp++] = tok->merges[m].left;
                }
            }
        }
    }
    return w;
}

size_t bpe_encode(const BpeTokenizer *tok, const uint8_t *text, size_t text_len,
                  uint16_t *out_ids, size_t max_out) {
    if (!out_ids || max_out == 0) return 0;
    uint32_t stack_buf[512];
    uint32_t *tmp = (max_out <= 512) ? stack_buf : (uint32_t *)malloc(max_out * sizeof(uint32_t));
    if (!tmp) return 0;
    size_t n = bpe_encode_u32(tok, text, text_len, tmp, max_out);
    for (size_t i = 0; i < n; i++) out_ids[i] = (uint16_t)tmp[i];
    if (tmp != stack_buf) free(tmp);
    return n;
}

size_t bpe_decode(const BpeTokenizer *tok, const uint16_t *ids, size_t num_ids,
                  uint8_t *out_bytes, size_t max_out) {
    if (!ids || num_ids == 0) return 0;
    uint32_t stack_buf[512];
    uint32_t *tmp = (num_ids <= 512) ? stack_buf : (uint32_t *)malloc(num_ids * sizeof(uint32_t));
    if (!tmp) return 0;
    for (size_t i = 0; i < num_ids; i++) tmp[i] = (uint32_t)ids[i];
    size_t w = bpe_decode_u32(tok, tmp, num_ids, out_bytes, max_out);
    if (tmp != stack_buf) free(tmp);
    return w;
}

/* Legacy disk structs for 100% backward-compatible load/save of HOPECOR4/6/7 */
typedef struct { uint16_t left, right; } BpeMergeU16;
typedef struct { uint16_t id, len; char str[32]; } BpeSpecialU16;

int bpe_save(const BpeTokenizer *tok, FILE *fp) {
    if (tok->is_gpt2_bpe) {
        if (tok->vocab_size > 65535 || tok->is_qwen2_pre) {
            /* v4 uint32_t GPT-2 / Qwen3 format (magic = -3) */
            int32_t magic = -3;
            int32_t hdr[7] = {
                tok->vocab_size, tok->num_merges, tok->n_special,
                (int32_t)tok->tok_bytes_len, (int32_t)tok->bos_id, (int32_t)tok->eos_id,
                tok->is_qwen2_pre ? 1 : 0
            };
            int ok = 1;
            ok &= (fwrite(&magic, sizeof(int32_t), 1, fp) == 1);
            ok &= (fwrite(hdr, sizeof(int32_t), 7, fp) == 7);
            ok &= (fwrite(tok->byte_to_id, sizeof(uint32_t), 256, fp) == 256);
            if (tok->num_merges > 0) {
                ok &= (fwrite(tok->merges,    sizeof(BpeMerge), (size_t)tok->num_merges, fp) == (size_t)tok->num_merges);
                ok &= (fwrite(tok->merge_out, sizeof(uint32_t), (size_t)tok->num_merges, fp) == (size_t)tok->num_merges);
            }
            ok &= (fwrite(tok->tok_off, sizeof(uint32_t), (size_t)tok->vocab_size, fp) == (size_t)tok->vocab_size);
            ok &= (fwrite(tok->tok_len, sizeof(uint16_t), (size_t)tok->vocab_size, fp) == (size_t)tok->vocab_size);
            if (tok->tok_bytes_len > 0) {
                ok &= (fwrite(tok->tok_bytes, 1, tok->tok_bytes_len, fp) == tok->tok_bytes_len);
            }
            if (tok->n_special > 0) {
                ok &= (fwrite(tok->special, sizeof(BpeSpecial), (size_t)tok->n_special, fp) == (size_t)tok->n_special);
            }
            return ok ? 0 : -1;
        }

        /* v3 uint16_t SmolLM2 format (magic = -2) */
        int32_t magic = -2;
        int32_t hdr[6] = {
            tok->vocab_size, tok->num_merges, tok->n_special,
            (int32_t)tok->tok_bytes_len, (int32_t)tok->bos_id, (int32_t)tok->eos_id
        };
        uint16_t b2id16[256];
        for (int i = 0; i < 256; i++) b2id16[i] = (uint16_t)tok->byte_to_id[i];
        int ok = 1;
        ok &= (fwrite(&magic, sizeof(int32_t), 1, fp) == 1);
        ok &= (fwrite(hdr, sizeof(int32_t), 6, fp) == 6);
        ok &= (fwrite(b2id16, sizeof(uint16_t), 256, fp) == 256);
        if (tok->num_merges > 0) {
            BpeMergeU16 *m16 = (BpeMergeU16 *)malloc((size_t)tok->num_merges * sizeof(BpeMergeU16));
            uint16_t *mo16   = (uint16_t *)malloc((size_t)tok->num_merges * sizeof(uint16_t));
            if (!m16 || !mo16) { free(m16); free(mo16); return -1; }
            for (int m = 0; m < tok->num_merges; m++) {
                m16[m].left  = (uint16_t)tok->merges[m].left;
                m16[m].right = (uint16_t)tok->merges[m].right;
                mo16[m]      = (uint16_t)tok->merge_out[m];
            }
            ok &= (fwrite(m16,  sizeof(BpeMergeU16), (size_t)tok->num_merges, fp) == (size_t)tok->num_merges);
            ok &= (fwrite(mo16, sizeof(uint16_t),    (size_t)tok->num_merges, fp) == (size_t)tok->num_merges);
            free(m16); free(mo16);
        }
        ok &= (fwrite(tok->tok_off, sizeof(uint32_t), (size_t)tok->vocab_size, fp) == (size_t)tok->vocab_size);
        ok &= (fwrite(tok->tok_len, sizeof(uint16_t), (size_t)tok->vocab_size, fp) == (size_t)tok->vocab_size);
        if (tok->tok_bytes_len > 0) {
            ok &= (fwrite(tok->tok_bytes, 1, tok->tok_bytes_len, fp) == tok->tok_bytes_len);
        }
        if (tok->n_special > 0) {
            BpeSpecialU16 sp16[BPE_MAX_SPECIAL];
            memset(sp16, 0, sizeof(sp16));
            for (int i = 0; i < tok->n_special; i++) {
                sp16[i].id  = (uint16_t)tok->special[i].id;
                sp16[i].len = tok->special[i].len;
                memcpy(sp16[i].str, tok->special[i].str, 32);
            }
            ok &= (fwrite(sp16, sizeof(BpeSpecialU16), (size_t)tok->n_special, fp) == (size_t)tok->n_special);
        }
        return ok ? 0 : -1;
    }

    int32_t hdr[2] = { tok->num_merges, tok->vocab_size };
    if (fwrite(hdr, sizeof(int32_t), 2, fp) != 2) return -1;
    if (tok->num_merges > 0) {
        BpeMergeU16 *m16 = (BpeMergeU16 *)malloc((size_t)tok->num_merges * sizeof(BpeMergeU16));
        if (!m16) return -1;
        for (int m = 0; m < tok->num_merges; m++) {
            m16[m].left  = (uint16_t)tok->merges[m].left;
            m16[m].right = (uint16_t)tok->merges[m].right;
        }
        int ok = (fwrite(m16, sizeof(BpeMergeU16), (size_t)tok->num_merges, fp) == (size_t)tok->num_merges);
        free(m16);
        if (!ok) return -1;
    }
    return 0;
}

int bpe_load(BpeTokenizer *tok, FILE *fp) {
    bpe_init(tok);
    int32_t first = 0;
    if (fread(&first, sizeof(int32_t), 1, fp) != 1) return -1;

    if (first == -3) {
        int32_t hdr[7] = {0};
        if (fread(hdr, sizeof(int32_t), 7, fp) != 7) return -1;
        int V = hdr[0], M = hdr[1], n_sp = hdr[2];
        uint32_t tb_len = (uint32_t)hdr[3];
        if (V <= 0 || V > BPE_MAX_VOCAB || M < 0 || M > BPE_MAX_MERGES || n_sp < 0 || n_sp > BPE_MAX_SPECIAL) {
            return -1;
        }
        tok->is_gpt2_bpe   = true;
        tok->is_qwen2_pre  = (hdr[6] != 0);
        tok->vocab_size    = V;
        tok->num_merges    = M;
        tok->merges_cap    = M;
        tok->n_special     = n_sp;
        tok->tok_bytes_len = tb_len;
        tok->bos_id        = (uint32_t)hdr[4];
        tok->eos_id        = (uint32_t)hdr[5];

        tok->merges    = (BpeMerge *)malloc((size_t)(M > 0 ? M : 1) * sizeof(BpeMerge));
        tok->merge_out = (uint32_t *)malloc((size_t)(M > 0 ? M : 1) * sizeof(uint32_t));
        tok->tok_off   = (uint32_t *)malloc((size_t)V * sizeof(uint32_t));
        tok->tok_len   = (uint16_t *)malloc((size_t)V * sizeof(uint16_t));
        tok->tok_bytes = (uint8_t *)malloc((size_t)(tb_len > 0 ? tb_len : 1));
        if (!tok->merges || !tok->merge_out || !tok->tok_off || !tok->tok_len || !tok->tok_bytes) {
            bpe_free(tok);
            return -1;
        }
        int ok = 1;
        ok &= (fread(tok->byte_to_id, sizeof(uint32_t), 256, fp) == 256);
        if (M > 0) {
            ok &= (fread(tok->merges,    sizeof(BpeMerge), (size_t)M, fp) == (size_t)M);
            ok &= (fread(tok->merge_out, sizeof(uint32_t), (size_t)M, fp) == (size_t)M);
        }
        ok &= (fread(tok->tok_off, sizeof(uint32_t), (size_t)V, fp) == (size_t)V);
        ok &= (fread(tok->tok_len, sizeof(uint16_t), (size_t)V, fp) == (size_t)V);
        if (tb_len > 0) ok &= (fread(tok->tok_bytes, 1, tb_len, fp) == tb_len);
        if (n_sp > 0) ok &= (fread(tok->special, sizeof(BpeSpecial), (size_t)n_sp, fp) == (size_t)n_sp);
        if (!ok || bpe_rebuild_index(tok) != 0) {
            bpe_free(tok);
            return -1;
        }
        return 0;
    }

    if (first == -2) {
        int32_t hdr[6] = {0};
        if (fread(hdr, sizeof(int32_t), 6, fp) != 6) return -1;
        int V = hdr[0], M = hdr[1], n_sp = hdr[2];
        uint32_t tb_len = (uint32_t)hdr[3];
        if (V <= 0 || V > 65536 || M < 0 || M > 65536 || n_sp < 0 || n_sp > BPE_MAX_SPECIAL) {
            return -1;
        }
        tok->is_gpt2_bpe   = true;
        tok->is_qwen2_pre  = false;
        tok->vocab_size    = V;
        tok->num_merges    = M;
        tok->merges_cap    = M;
        tok->n_special     = n_sp;
        tok->tok_bytes_len = tb_len;
        tok->bos_id        = (uint32_t)(uint16_t)hdr[4];
        tok->eos_id        = (uint32_t)(uint16_t)hdr[5];

        tok->merges    = (BpeMerge *)malloc((size_t)(M > 0 ? M : 1) * sizeof(BpeMerge));
        tok->merge_out = (uint32_t *)malloc((size_t)(M > 0 ? M : 1) * sizeof(uint32_t));
        tok->tok_off   = (uint32_t *)malloc((size_t)V * sizeof(uint32_t));
        tok->tok_len   = (uint16_t *)malloc((size_t)V * sizeof(uint16_t));
        tok->tok_bytes = (uint8_t *)malloc((size_t)(tb_len > 0 ? tb_len : 1));
        if (!tok->merges || !tok->merge_out || !tok->tok_off || !tok->tok_len || !tok->tok_bytes) {
            bpe_free(tok);
            return -1;
        }
        uint16_t b2id16[256];
        int ok = (fread(b2id16, sizeof(uint16_t), 256, fp) == 256);
        for (int i = 0; i < 256; i++) tok->byte_to_id[i] = (uint32_t)b2id16[i];
        if (ok && M > 0) {
            BpeMergeU16 *m16 = (BpeMergeU16 *)malloc((size_t)M * sizeof(BpeMergeU16));
            uint16_t *mo16   = (uint16_t *)malloc((size_t)M * sizeof(uint16_t));
            if (!m16 || !mo16) { free(m16); free(mo16); bpe_free(tok); return -1; }
            ok &= (fread(m16,  sizeof(BpeMergeU16), (size_t)M, fp) == (size_t)M);
            ok &= (fread(mo16, sizeof(uint16_t),    (size_t)M, fp) == (size_t)M);
            for (int m = 0; m < M; m++) {
                tok->merges[m].left  = (uint32_t)m16[m].left;
                tok->merges[m].right = (uint32_t)m16[m].right;
                tok->merge_out[m]    = (uint32_t)mo16[m];
            }
            free(m16); free(mo16);
        }
        ok &= (fread(tok->tok_off, sizeof(uint32_t), (size_t)V, fp) == (size_t)V);
        ok &= (fread(tok->tok_len, sizeof(uint16_t), (size_t)V, fp) == (size_t)V);
        if (tb_len > 0) ok &= (fread(tok->tok_bytes, 1, tb_len, fp) == tb_len);
        if (ok && n_sp > 0) {
            BpeSpecialU16 sp16[BPE_MAX_SPECIAL];
            ok &= (fread(sp16, sizeof(BpeSpecialU16), (size_t)n_sp, fp) == (size_t)n_sp);
            for (int i = 0; i < n_sp; i++) {
                tok->special[i].id  = (uint32_t)sp16[i].id;
                tok->special[i].len = sp16[i].len;
                memcpy(tok->special[i].str, sp16[i].str, 32);
            }
        }
        if (!ok || bpe_rebuild_index(tok) != 0) {
            bpe_free(tok);
            return -1;
        }
        return 0;
    }

    int32_t v_sz = 0;
    if (fread(&v_sz, sizeof(int32_t), 1, fp) != 1) return -1;
    if (first < 0 || first > 65535) return -1;
    tok->num_merges = first;
    tok->vocab_size = v_sz;
    if (tok->num_merges > 0) {
        tok->merges = (BpeMerge *)malloc((size_t)tok->num_merges * sizeof(BpeMerge));
        BpeMergeU16 *m16 = (BpeMergeU16 *)malloc((size_t)tok->num_merges * sizeof(BpeMergeU16));
        if (!tok->merges || !m16) { free(m16); bpe_free(tok); return -1; }
        tok->merges_cap = tok->num_merges;
        int ok = (fread(m16, sizeof(BpeMergeU16), (size_t)tok->num_merges, fp) == (size_t)tok->num_merges);
        for (int m = 0; m < tok->num_merges; m++) {
            tok->merges[m].left  = (uint32_t)m16[m].left;
            tok->merges[m].right = (uint32_t)m16[m].right;
        }
        free(m16);
        if (!ok) { bpe_free(tok); return -1; }
    }
    if (bpe_rebuild_index(tok) != 0) { bpe_free(tok); return -1; }
    return 0;
}
