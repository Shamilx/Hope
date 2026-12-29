#include "hope/quant.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX2__)
#  define HOPE_Q4_AVX2 1
#  define HOPE_Q8_SSE2 1
#  include <immintrin.h>
#elif defined(__ARM_NEON)
#  define HOPE_Q4_NEON 1
#  define HOPE_Q8_SSE2 0
#  include <arm_neon.h>
#elif defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#  define HOPE_Q4_SSE2 1
#  define HOPE_Q8_SSE2 1
#  include <emmintrin.h>
#else
#  define HOPE_Q8_SSE2 0
#endif

#ifndef HOPE_Q4_AVX2
#  define HOPE_Q4_AVX2 0
#endif
#ifndef HOPE_Q4_NEON
#  define HOPE_Q4_NEON 0
#endif
#ifndef HOPE_Q4_SSE2
#  define HOPE_Q4_SSE2 0
#endif

_Static_assert(sizeof(Q4Block) == 18, "Q4Block must be exactly 18 bytes");

#define HOPE_MATVEC_OMP_MIN_ELEMS 262144U

/* ============================================================================
 * IEEE-754 FP16 <-> FP32 conversion (strict-aliasing compliant)
 * ============================================================================ */
uint16_t hope_fp32_to_fp16(float f) {
    uint32_t x;
    memcpy(&x, &f, sizeof(x));
    uint32_t sign  = (x >> 16) & 0x8000u;
    int32_t  f_exp = (int32_t)((x >> 23) & 0xFFu) - 127;
    uint32_t mant  = x & 0x007FFFFFu;

    if (f_exp == 128) {
        return (uint16_t)(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    if (f_exp > 15) {
        return (uint16_t)(sign | 0x7BFFu); /* saturate to max finite fp16 (65504) */
    }
    if (f_exp < -14) {
        if (f_exp < -24) return (uint16_t)sign;
        mant |= 0x00800000u;
        int shift = (-14 - f_exp) + 13;
        uint32_t round_bit = 1u << (shift - 1);
        uint32_t m = (mant + round_bit) >> shift;
        return (uint16_t)(sign | m);
    }

    uint32_t h_exp   = (uint32_t)(f_exp + 15);
    uint32_t rounded = mant + 0x00000FFFu + ((mant >> 13) & 1u);
    if (rounded & 0x00800000u) {
        rounded = 0u;
        h_exp++;
    }
    if (h_exp >= 31u) {
        return (uint16_t)(sign | 0x7BFFu);
    }
    return (uint16_t)(sign | (h_exp << 10) | (rounded >> 13));
}

float hope_fp16_to_fp32(uint16_t h) {
    uint32_t sign  = (uint32_t)(h & 0x8000u) << 16;
    uint32_t h_exp = (uint32_t)((h >> 10) & 0x1Fu);
    uint32_t mant  = (uint32_t)(h & 0x03FFu);
    uint32_t bits;

    if (h_exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            int32_t e = -14;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                e--;
            }
            mant &= 0x03FFu;
            bits = sign | ((uint32_t)(e + 127) << 23) | (mant << 13);
        }
    } else if (h_exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((h_exp + 112u) << 23) | (mant << 13);
    }

    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

#if HOPE_Q4_AVX2 || HOPE_Q4_SSE2
/* Exact branchless 4-wide IEEE-754 FP16 -> FP32 conversion in SSE2 */
static inline __m128 hope_fp16_to_fp32_x4_sse2(uint16_t h0, uint16_t h1,
                                               uint16_t h2, uint16_t h3) {
    __m128i vh   = _mm_set_epi32((int)h3, (int)h2, (int)h1, (int)h0);
    __m128i zero = _mm_setzero_si128();
    __m128i sign = _mm_slli_epi32(_mm_and_si128(vh, _mm_set1_epi32(0x8000)), 16);
    __m128i vexp = _mm_and_si128(_mm_srli_epi32(vh, 10), _mm_set1_epi32(0x1F));
    __m128i mant = _mm_and_si128(vh, _mm_set1_epi32(0x03FF));

    /* Normal path: sign | ((vexp + 112) << 23) | (mant << 13) */
    __m128i norm_exp  = _mm_slli_epi32(_mm_add_epi32(vexp, _mm_set1_epi32(112)), 23);
    __m128i norm_bits = _mm_or_si128(sign, _mm_or_si128(norm_exp, _mm_slli_epi32(mant, 13)));

    /* Inf/NaN patch (vexp == 31): force exponent bits to 0xFF */
    __m128i is_inf = _mm_cmpeq_epi32(vexp, _mm_set1_epi32(31));
    norm_bits = _mm_or_si128(norm_bits, _mm_and_si128(is_inf, _mm_set1_epi32(0x7F800000)));

    /* Subnormal and zero path (vexp == 0): sign | (float(mant) * 2^-24) */
    __m128i is_sub   = _mm_cmpeq_epi32(vexp, zero);
    __m128  sub_f    = _mm_mul_ps(_mm_cvtepi32_ps(mant), _mm_set1_ps(5.960464477539063e-8f));
    __m128i sub_bits = _mm_or_si128(sign, _mm_castps_si128(sub_f));

    __m128i res = _mm_or_si128(_mm_andnot_si128(is_sub, norm_bits),
                               _mm_and_si128(is_sub, sub_bits));
    return _mm_castsi128_ps(res);
}
#endif

/* ============================================================================
 * Q8_0 Implementation
 * ============================================================================ */
int q8_matrix_init_empty(Q8Matrix *m, int rows, int cols) {
    memset(m, 0, sizeof(*m));
    if (rows <= 0 || cols <= 0) return -1;
    m->rows   = rows;
    m->cols   = cols;
    m->q      = (int8_t *)malloc((size_t)rows * (size_t)cols);
    m->scales = (float *)malloc((size_t)rows * sizeof(float));
    if (!m->q || !m->scales) {
        q8_matrix_free(m);
        return -1;
    }
    return 0;
}

void q8_quantize_vec(const float *x, int n, int8_t *xq, float *x_scale) {
    float max_abs = 0.0f;
    for (int i = 0; i < n; i++) {
        float a = fabsf(x[i]);
        if (a > max_abs) max_abs = a;
    }
    if (max_abs < 1e-12f) {
        *x_scale = 0.0f;
        memset(xq, 0, (size_t)n);
        return;
    }
    float scale = max_abs / 127.0f;
    float inv   = 127.0f / max_abs;
    *x_scale = scale;
    for (int i = 0; i < n; i++) {
        float v = x[i] * inv;
        int iv = (int)(v >= 0.0f ? (v + 0.5f) : (v - 0.5f));
        if (iv >  127) iv =  127;
        if (iv < -127) iv = -127;
        xq[i] = (int8_t)iv;
    }
}

void q8_quantize_vec_i16(const float *x, int n, int16_t *x16, float *x_scale) {
    float max_abs = 0.0f;
    for (int i = 0; i < n; i++) {
        float a = fabsf(x[i]);
        if (a > max_abs) max_abs = a;
    }
    if (max_abs < 1e-12f) {
        *x_scale = 0.0f;
        memset(x16, 0, (size_t)n * sizeof(int16_t));
        return;
    }
    float scale = max_abs / 127.0f;
    float inv   = 127.0f / max_abs;
    *x_scale = scale;
    for (int i = 0; i < n; i++) {
        float v = x[i] * inv;
        int iv = (int)(v >= 0.0f ? (v + 0.5f) : (v - 0.5f));
        if (iv >  127) iv =  127;
        if (iv < -127) iv = -127;
        x16[i] = (int16_t)iv;
    }
}

static inline void q8_matvec_4rows(const Q8Matrix *m, int r,
                                   const int16_t *x16, float x_scale,
                                   float *y, int add_to_y) {
    const int cols = m->cols;
    const int8_t *w0 = m->q + (size_t)(r + 0) * (size_t)cols;
    const int8_t *w1 = m->q + (size_t)(r + 1) * (size_t)cols;
    const int8_t *w2 = m->q + (size_t)(r + 2) * (size_t)cols;
    const int8_t *w3 = m->q + (size_t)(r + 3) * (size_t)cols;
#if HOPE_Q8_SSE2
    __m128i a0 = _mm_setzero_si128();
    __m128i a1 = _mm_setzero_si128();
    __m128i a2 = _mm_setzero_si128();
    __m128i a3 = _mm_setzero_si128();
    __m128i zero = _mm_setzero_si128();
    int i = 0;
    for (; i + 15 < cols; i += 16) {
        __m128i vx0 = _mm_loadu_si128((const __m128i *)(x16 + i));
        __m128i vx1 = _mm_loadu_si128((const __m128i *)(x16 + i + 8));

        __m128i vw = _mm_loadu_si128((const __m128i *)(w0 + i));
        a0 = _mm_add_epi32(a0, _mm_madd_epi16(_mm_srai_epi16(_mm_unpacklo_epi8(zero, vw), 8), vx0));
        a0 = _mm_add_epi32(a0, _mm_madd_epi16(_mm_srai_epi16(_mm_unpackhi_epi8(zero, vw), 8), vx1));

        vw = _mm_loadu_si128((const __m128i *)(w1 + i));
        a1 = _mm_add_epi32(a1, _mm_madd_epi16(_mm_srai_epi16(_mm_unpacklo_epi8(zero, vw), 8), vx0));
        a1 = _mm_add_epi32(a1, _mm_madd_epi16(_mm_srai_epi16(_mm_unpackhi_epi8(zero, vw), 8), vx1));

        vw = _mm_loadu_si128((const __m128i *)(w2 + i));
        a2 = _mm_add_epi32(a2, _mm_madd_epi16(_mm_srai_epi16(_mm_unpacklo_epi8(zero, vw), 8), vx0));
        a2 = _mm_add_epi32(a2, _mm_madd_epi16(_mm_srai_epi16(_mm_unpackhi_epi8(zero, vw), 8), vx1));

        vw = _mm_loadu_si128((const __m128i *)(w3 + i));
        a3 = _mm_add_epi32(a3, _mm_madd_epi16(_mm_srai_epi16(_mm_unpacklo_epi8(zero, vw), 8), vx0));
        a3 = _mm_add_epi32(a3, _mm_madd_epi16(_mm_srai_epi16(_mm_unpackhi_epi8(zero, vw), 8), vx1));
    }
    __m128i t0  = _mm_unpacklo_epi32(a0, a1);
    __m128i t1  = _mm_unpackhi_epi32(a0, a1);
    __m128i t2  = _mm_unpacklo_epi32(a2, a3);
    __m128i t3  = _mm_unpackhi_epi32(a2, a3);
    __m128i s01 = _mm_add_epi32(t0, t1);
    __m128i s23 = _mm_add_epi32(t2, t3);
    __m128i sums = _mm_add_epi32(_mm_unpacklo_epi64(s01, s23),
                                 _mm_unpackhi_epi64(s01, s23));
    if (i < cols) {
        int32_t tmp[4];
        _mm_storeu_si128((__m128i *)tmp, sums);
        for (; i < cols; i++) {
            int32_t xv = (int32_t)x16[i];
            tmp[0] += (int32_t)w0[i] * xv;
            tmp[1] += (int32_t)w1[i] * xv;
            tmp[2] += (int32_t)w2[i] * xv;
            tmp[3] += (int32_t)w3[i] * xv;
        }
        sums = _mm_loadu_si128((const __m128i *)tmp);
    }
    __m128 vf  = _mm_cvtepi32_ps(sums);
    __m128 vsc = _mm_mul_ps(_mm_loadu_ps(m->scales + r), _mm_set1_ps(x_scale));
    __m128 res = _mm_mul_ps(vf, vsc);
    if (add_to_y) res = _mm_add_ps(_mm_loadu_ps(y + r), res);
    _mm_storeu_ps(y + r, res);
#else
    (void)w0; (void)w1; (void)w2; (void)w3;
    for (int k = 0; k < 4; k++) {
        const int8_t *wk = m->q + (size_t)(r + k) * (size_t)cols;
        int32_t s = 0;
        for (int i = 0; i < cols; i++) s += (int32_t)wk[i] * (int32_t)x16[i];
        float v = (float)s * (m->scales[r + k] * x_scale);
        y[r + k] = add_to_y ? (y[r + k] + v) : v;
    }
#endif
}

void q8_matvec_i16(const Q8Matrix *m, const int16_t *x16, float x_scale,
                   float *y, int add_to_y, int use_omp) {
    const int rows = m->rows;
    const int cols = m->cols;
    const int n4   = rows & ~3;
#ifdef _OPENMP
    if (use_omp && (size_t)rows * (size_t)cols >= HOPE_MATVEC_OMP_MIN_ELEMS) {
        int r;
        #pragma omp parallel for schedule(static)
        for (r = 0; r < n4; r += 4) {
            q8_matvec_4rows(m, r, x16, x_scale, y, add_to_y);
        }
    } else
#endif
    {
        (void)use_omp;
        for (int r = 0; r < n4; r += 4) {
            q8_matvec_4rows(m, r, x16, x_scale, y, add_to_y);
        }
    }
    for (int r = n4; r < rows; r++) {
        const int8_t *wr = m->q + (size_t)r * (size_t)cols;
        int32_t s = 0;
        for (int i = 0; i < cols; i++) s += (int32_t)wr[i] * (int32_t)x16[i];
        float v = (float)s * (m->scales[r] * x_scale);
        y[r] = add_to_y ? (y[r] + v) : v;
    }
}

int q8_matrix_quantize(Q8Matrix *dst, const float *src_fp32, int rows, int cols) {
    if (q8_matrix_init_empty(dst, rows, cols) != 0) return -1;
    for (int r = 0; r < rows; r++) {
        q8_quantize_vec(src_fp32 + (size_t)r * (size_t)cols, cols,
                        dst->q + (size_t)r * (size_t)cols, &dst->scales[r]);
    }
    return 0;
}

void q8_matrix_free(Q8Matrix *m) {
    free(m->q);
    free(m->scales);
    memset(m, 0, sizeof(*m));
}

int32_t q8_dot_i8_raw(const int8_t *w, const int8_t *x, int n) {
#if HOPE_Q8_SSE2
    __m128i acc0 = _mm_setzero_si128();
    __m128i acc1 = _mm_setzero_si128();
    __m128i zero = _mm_setzero_si128();
    int i = 0;
    for (; i + 15 < n; i += 16) {
        __m128i vw = _mm_loadu_si128((const __m128i *)(w + i));
        __m128i vx = _mm_loadu_si128((const __m128i *)(x + i));

        __m128i w_lo = _mm_srai_epi16(_mm_unpacklo_epi8(zero, vw), 8);
        __m128i x_lo = _mm_srai_epi16(_mm_unpacklo_epi8(zero, vx), 8);
        __m128i w_hi = _mm_srai_epi16(_mm_unpackhi_epi8(zero, vw), 8);
        __m128i x_hi = _mm_srai_epi16(_mm_unpackhi_epi8(zero, vx), 8);

        acc0 = _mm_add_epi32(acc0, _mm_madd_epi16(w_lo, x_lo));
        acc1 = _mm_add_epi32(acc1, _mm_madd_epi16(w_hi, x_hi));
    }
    acc0 = _mm_add_epi32(acc0, acc1);
    __m128i shuf = _mm_shuffle_epi32(acc0, _MM_SHUFFLE(2, 3, 0, 1));
    acc0 = _mm_add_epi32(acc0, shuf);
    shuf = _mm_shuffle_epi32(acc0, _MM_SHUFFLE(1, 0, 3, 2));
    acc0 = _mm_add_epi32(acc0, shuf);
    int32_t sum = _mm_cvtsi128_si32(acc0);
    for (; i < n; i++) sum += (int32_t)w[i] * (int32_t)x[i];
    return sum;
#else
    int32_t sum = 0;
    for (int i = 0; i < n; i++) sum += (int32_t)w[i] * (int32_t)x[i];
    return sum;
#endif
}

void q8_dequant_row(const Q8Matrix *m, int row, float *dst_fp32) {
    const int8_t *qr = m->q + (size_t)row * (size_t)m->cols;
    const float sc   = m->scales[row];
    for (int c = 0; c < m->cols; c++) {
        dst_fp32[c] = (float)qr[c] * sc;
    }
}

int q8_matrix_save(const Q8Matrix *m, FILE *fp) {
    int32_t hdr[2] = { (int32_t)m->rows, (int32_t)m->cols };
    size_t n = (size_t)m->rows * (size_t)m->cols;
    int ok = 1;
    ok &= (fwrite(hdr, sizeof(int32_t), 2, fp) == 2);
    ok &= (fwrite(m->scales, sizeof(float), (size_t)m->rows, fp) == (size_t)m->rows);
    ok &= (fwrite(m->q, sizeof(int8_t), n, fp) == n);
    return ok ? 0 : -1;
}

int q8_matrix_load(Q8Matrix *m, FILE *fp) {
    int32_t hdr[2] = {0, 0};
    if (fread(hdr, sizeof(int32_t), 2, fp) != 2) return -1;
    if (q8_matrix_init_empty(m, (int)hdr[0], (int)hdr[1]) != 0) return -1;
    size_t n = (size_t)m->rows * (size_t)m->cols;
    int ok = 1;
    ok &= (fread(m->scales, sizeof(float), (size_t)m->rows, fp) == (size_t)m->rows);
    ok &= (fread(m->q, sizeof(int8_t), n, fp) == n);
    if (!ok) { q8_matrix_free(m); return -1; }
    return 0;
}

/* ============================================================================
 * Q4_0 Implementation (Block-32, 4.5 bits/weight, llama.cpp split-half packing)
 * ============================================================================ */
static void q4_quantize_block_f32(const float *src, int len, Q4Block *blk) {
    float buf[Q4_BLK];
    for (int i = 0; i < len; i++) buf[i] = isfinite(src[i]) ? src[i] : 0.0f;
    for (int i = len; i < Q4_BLK; i++) buf[i] = 0.0f;

    float amax = 0.0f;
    float vmax = 0.0f;
    for (int i = 0; i < Q4_BLK; i++) {
        float a = fabsf(buf[i]);
        if (a > amax) {
            amax = a;
            vmax = buf[i];
        }
    }

    if (amax < 1e-12f) {
        blk->d_f16 = 0u;
        memset(blk->qs, 0x88, 16); /* q[i] = 8 -> (8 - 8) = 0 */
        return;
    }

    /* Signed llama.cpp scale: maps vmax exactly to -8 (q=0), 12.5% finer step */
    float d_raw = vmax / -8.0f;
    uint16_t d16 = hope_fp32_to_fp16(d_raw);
    float d = hope_fp16_to_fp32(d16);
    if (d == 0.0f) {
        blk->d_f16 = 0u;
        memset(blk->qs, 0x88, 16);
        return;
    }

    float inv_d = 1.0f / d;
    blk->d_f16 = d16;
    for (int j = 0; j < 16; j++) {
        float v0 = buf[j] * inv_d;
        float v1 = buf[j + 16] * inv_d;
        if (!(v0 >= -8.0f)) v0 = -8.0f; else if (v0 > 7.0f) v0 = 7.0f;
        if (!(v1 >= -8.0f)) v1 = -8.0f; else if (v1 > 7.0f) v1 = 7.0f;
        int q0 = (int)(v0 >= 0.0f ? (v0 + 0.5f) : (v0 - 0.5f));
        int q1 = (int)(v1 >= 0.0f ? (v1 + 0.5f) : (v1 - 0.5f));
        if (q0 < -8) q0 = -8;
        if (q0 >  7) q0 =  7;
        if (q1 < -8) q1 = -8;
        if (q1 >  7) q1 =  7;
        uint8_t u0 = (uint8_t)(q0 + 8);
        uint8_t u1 = (uint8_t)(q1 + 8);
        blk->qs[j] = (uint8_t)((u0 & 0x0Fu) | ((u1 & 0x0Fu) << 4));
    }
}

int q4_matrix_init_empty(Q4Matrix *m, int rows, int cols) {
    memset(m, 0, sizeof(*m));
    if (rows <= 0 || cols <= 0) return -1;
    int nb = (cols + Q4_BLK - 1) / Q4_BLK;
    m->rows     = rows;
    m->cols     = cols;
    m->n_blocks = nb;
    m->blocks   = (Q4Block *)malloc((size_t)rows * (size_t)nb * sizeof(Q4Block));
    if (!m->blocks) {
        q4_matrix_free(m);
        return -1;
    }
    return 0;
}

int q4_matrix_quantize(Q4Matrix *dst, const float *src_fp32, int rows, int cols) {
    if (q4_matrix_init_empty(dst, rows, cols) != 0) return -1;
    const int nb = dst->n_blocks;
    for (int r = 0; r < rows; r++) {
        const float *row = src_fp32 + (size_t)r * (size_t)cols;
        Q4Block *rb = dst->blocks + (size_t)r * (size_t)nb;
        for (int bi = 0; bi < nb; bi++) {
            int off = bi * Q4_BLK;
            int len = cols - off;
            if (len > Q4_BLK) len = Q4_BLK;
            q4_quantize_block_f32(row + off, len, &rb[bi]);
        }
    }
    return 0;
}

int q4_matrix_from_q8(Q4Matrix *dst, const Q8Matrix *src_q8) {
    if (!src_q8 || !src_q8->q || !src_q8->scales) return -1;
    const int rows = src_q8->rows;
    const int cols = src_q8->cols;
    if (q4_matrix_init_empty(dst, rows, cols) != 0) return -1;

    float *row_tmp = (float *)malloc((size_t)cols * sizeof(float));
    if (!row_tmp) {
        q4_matrix_free(dst);
        return -1;
    }

    const int nb = dst->n_blocks;
    for (int r = 0; r < rows; r++) {
        q8_dequant_row(src_q8, r, row_tmp);
        Q4Block *rb = dst->blocks + (size_t)r * (size_t)nb;
        for (int bi = 0; bi < nb; bi++) {
            int off = bi * Q4_BLK;
            int len = cols - off;
            if (len > Q4_BLK) len = Q4_BLK;
            q4_quantize_block_f32(row_tmp + off, len, &rb[bi]);
        }
    }

    free(row_tmp);
    return 0;
}

void q4_matrix_free(Q4Matrix *m) {
    free(m->blocks);
    memset(m, 0, sizeof(*m));
}

void q4_quantize_vec_blocks(const float *x, int cols, Q8ActBlock *xb) {
    const int nb = (cols + Q4_BLK - 1) / Q4_BLK;
    for (int bi = 0; bi < nb; bi++) {
        const int off = bi * Q4_BLK;
        int len = cols - off;
        if (len > Q4_BLK) len = Q4_BLK;

        float max_abs = 0.0f;
        for (int i = 0; i < len; i++) {
            float a = fabsf(x[off + i]);
            if (a > max_abs) max_abs = a;
        }

        if (max_abs < 1e-12f) {
            xb[bi].d    = 0.0f;
            xb[bi].sum8 = 0;
            memset(xb[bi].q, 0, sizeof(xb[bi].q));
            continue;
        }

        float scale = max_abs / 127.0f;
        float inv   = 127.0f / max_abs;
        xb[bi].d    = scale;
        int32_t s   = 0;
        for (int i = 0; i < len; i++) {
            float v = x[off + i] * inv;
            int iv = (int)(v >= 0.0f ? (v + 0.5f) : (v - 0.5f));
            if (iv >  127) iv =  127;
            if (iv < -127) iv = -127;
            xb[bi].q[i] = (int16_t)iv;
            s += iv;
        }
        for (int i = len; i < Q4_BLK; i++) {
            xb[bi].q[i] = 0;
        }
        xb[bi].sum8 = s * 8;
    }
}

static inline float q4_dot_row_scalar(const Q4Block *rb, const Q8ActBlock *xb, int nb) {
    float acc = 0.0f;
    for (int bi = 0; bi < nb; bi++) {
        const uint8_t *qs = rb[bi].qs;
        const int16_t *xq = xb[bi].q;
        int32_t sum = 0;
        for (int j = 0; j < 16; j++) {
            uint8_t byte = qs[j];
            sum += (int32_t)(byte & 0x0Fu) * (int32_t)xq[j]
                 + (int32_t)(byte >> 4)    * (int32_t)xq[j + 16];
        }
        float dw = hope_fp16_to_fp32(rb[bi].d_f16);
        acc += (float)(sum - xb[bi].sum8) * (dw * xb[bi].d);
    }
    return acc;
}

void q4_matvec_scalar(const Q4Matrix *m, const Q8ActBlock *xb,
                      float *y, int add_to_y) {
    const int rows = m->rows;
    const int nb   = m->n_blocks;
    for (int r = 0; r < rows; r++) {
        float v = q4_dot_row_scalar(m->blocks + (size_t)r * (size_t)nb, xb, nb);
        y[r] = add_to_y ? (y[r] + v) : v;
    }
}

static inline void q4_matvec_4rows(const Q4Matrix *m, int r,
                                   const Q8ActBlock *xb,
                                   float *y, int add_to_y) {
    const int nb = m->n_blocks;
    const Q4Block *rb0 = m->blocks + (size_t)(r + 0) * (size_t)nb;
    const Q4Block *rb1 = m->blocks + (size_t)(r + 1) * (size_t)nb;
    const Q4Block *rb2 = m->blocks + (size_t)(r + 2) * (size_t)nb;
    const Q4Block *rb3 = m->blocks + (size_t)(r + 3) * (size_t)nb;

#if HOPE_Q4_AVX2
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    __m128 facc = _mm_setzero_ps();

    for (int bi = 0; bi < nb; bi++) {
        const __m256i vx_lo = _mm256_loadu_si256((const __m256i *)(xb[bi].q));
        const __m256i vx_hi = _mm256_loadu_si256((const __m256i *)(xb[bi].q + 16));

        __m128i bytes, lo, hi;
        __m256i acc256;

        bytes  = _mm_loadu_si128((const __m128i *)rb0[bi].qs);
        lo     = _mm_and_si128(bytes, mask0f);
        hi     = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask0f);
        acc256 = _mm256_add_epi32(_mm256_madd_epi16(_mm256_cvtepu8_epi16(lo), vx_lo),
                                  _mm256_madd_epi16(_mm256_cvtepu8_epi16(hi), vx_hi));
        __m128i p0 = _mm_add_epi32(_mm256_castsi256_si128(acc256), _mm256_extracti128_si256(acc256, 1));

        bytes  = _mm_loadu_si128((const __m128i *)rb1[bi].qs);
        lo     = _mm_and_si128(bytes, mask0f);
        hi     = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask0f);
        acc256 = _mm256_add_epi32(_mm256_madd_epi16(_mm256_cvtepu8_epi16(lo), vx_lo),
                                  _mm256_madd_epi16(_mm256_cvtepu8_epi16(hi), vx_hi));
        __m128i p1 = _mm_add_epi32(_mm256_castsi256_si128(acc256), _mm256_extracti128_si256(acc256, 1));

        bytes  = _mm_loadu_si128((const __m128i *)rb2[bi].qs);
        lo     = _mm_and_si128(bytes, mask0f);
        hi     = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask0f);
        acc256 = _mm256_add_epi32(_mm256_madd_epi16(_mm256_cvtepu8_epi16(lo), vx_lo),
                                  _mm256_madd_epi16(_mm256_cvtepu8_epi16(hi), vx_hi));
        __m128i p2 = _mm_add_epi32(_mm256_castsi256_si128(acc256), _mm256_extracti128_si256(acc256, 1));

        bytes  = _mm_loadu_si128((const __m128i *)rb3[bi].qs);
        lo     = _mm_and_si128(bytes, mask0f);
        hi     = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask0f);
        acc256 = _mm256_add_epi32(_mm256_madd_epi16(_mm256_cvtepu8_epi16(lo), vx_lo),
                                  _mm256_madd_epi16(_mm256_cvtepu8_epi16(hi), vx_hi));
        __m128i p3 = _mm_add_epi32(_mm256_castsi256_si128(acc256), _mm256_extracti128_si256(acc256, 1));

        __m128i t0   = _mm_unpacklo_epi32(p0, p1);
        __m128i t1   = _mm_unpackhi_epi32(p0, p1);
        __m128i t2   = _mm_unpacklo_epi32(p2, p3);
        __m128i t3   = _mm_unpackhi_epi32(p2, p3);
        __m128i s01  = _mm_add_epi32(t0, t1);
        __m128i s23  = _mm_add_epi32(t2, t3);
        __m128i sums = _mm_add_epi32(_mm_unpacklo_epi64(s01, s23),
                                     _mm_unpackhi_epi64(s01, s23));
        sums = _mm_sub_epi32(sums, _mm_set1_epi32(xb[bi].sum8));

        __m128 vf  = _mm_cvtepi32_ps(sums);
        __m128 vd  = hope_fp16_to_fp32_x4_sse2(rb0[bi].d_f16, rb1[bi].d_f16,
                                               rb2[bi].d_f16, rb3[bi].d_f16);
        __m128 vsc = _mm_mul_ps(vd, _mm_set1_ps(xb[bi].d));
        facc = _mm_add_ps(facc, _mm_mul_ps(vf, vsc));
    }

    if (add_to_y) facc = _mm_add_ps(_mm_loadu_ps(y + r), facc);
    _mm_storeu_ps(y + r, facc);

#elif HOPE_Q4_NEON
    const uint8x16_t mask0f = vdupq_n_u8(0x0F);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int bi = 0; bi < nb; bi++) {
        const int16x8_t x0 = vld1q_s16(xb[bi].q);
        const int16x8_t x1 = vld1q_s16(xb[bi].q + 8);
        const int16x8_t x2 = vld1q_s16(xb[bi].q + 16);
        const int16x8_t x3 = vld1q_s16(xb[bi].q + 24);
        const int32_t sum8 = xb[bi].sum8;
        const float xd     = xb[bi].d;
        const Q4Block *rbs[4] = { &rb0[bi], &rb1[bi], &rb2[bi], &rb3[bi] };
        float vals[4];

        for (int k = 0; k < 4; k++) {
            uint8x16_t bytes = vld1q_u8(rbs[k]->qs);
            uint8x16_t lo = vandq_u8(bytes, mask0f);
            uint8x16_t hi = vshrq_n_u8(bytes, 4);

            int16x8_t q0 = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(lo)));
            int16x8_t q1 = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(lo)));
            int16x8_t q2 = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(hi)));
            int16x8_t q3 = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(hi)));

            int32x4_t p = vmull_s16(vget_low_s16(q0), vget_low_s16(x0));
            p = vmlal_s16(p, vget_high_s16(q0), vget_high_s16(x0));
            p = vmlal_s16(p, vget_low_s16(q1),  vget_low_s16(x1));
            p = vmlal_s16(p, vget_high_s16(q1), vget_high_s16(x1));
            p = vmlal_s16(p, vget_low_s16(q2),  vget_low_s16(x2));
            p = vmlal_s16(p, vget_high_s16(q2), vget_high_s16(x2));
            p = vmlal_s16(p, vget_low_s16(q3),  vget_low_s16(x3));
            p = vmlal_s16(p, vget_high_s16(q3), vget_high_s16(x3));

            int32x2_t s2 = vadd_s32(vget_low_s32(p), vget_high_s32(p));
            s2 = vpadd_s32(s2, s2);
            int32_t dot = vget_lane_s32(s2, 0) - sum8;
            vals[k] = (float)dot * (hope_fp16_to_fp32(rbs[k]->d_f16) * xd);
        }
        acc0 += vals[0]; acc1 += vals[1]; acc2 += vals[2]; acc3 += vals[3];
    }

    y[r + 0] = add_to_y ? (y[r + 0] + acc0) : acc0;
    y[r + 1] = add_to_y ? (y[r + 1] + acc1) : acc1;
    y[r + 2] = add_to_y ? (y[r + 2] + acc2) : acc2;
    y[r + 3] = add_to_y ? (y[r + 3] + acc3) : acc3;

#elif HOPE_Q4_SSE2
    const __m128i zero   = _mm_setzero_si128();
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    __m128 facc = _mm_setzero_ps();

    for (int bi = 0; bi < nb; bi++) {
        const __m128i vx0 = _mm_loadu_si128((const __m128i *)(xb[bi].q));
        const __m128i vx1 = _mm_loadu_si128((const __m128i *)(xb[bi].q + 8));
        const __m128i vx2 = _mm_loadu_si128((const __m128i *)(xb[bi].q + 16));
        const __m128i vx3 = _mm_loadu_si128((const __m128i *)(xb[bi].q + 24));

        __m128i bytes, lo, hi;

        bytes = _mm_loadu_si128((const __m128i *)rb0[bi].qs);
        lo = _mm_and_si128(bytes, mask0f);
        hi = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask0f);
        __m128i p0 = _mm_add_epi32(
            _mm_add_epi32(_mm_madd_epi16(_mm_unpacklo_epi8(lo, zero), vx0),
                          _mm_madd_epi16(_mm_unpackhi_epi8(lo, zero), vx1)),
            _mm_add_epi32(_mm_madd_epi16(_mm_unpacklo_epi8(hi, zero), vx2),
                          _mm_madd_epi16(_mm_unpackhi_epi8(hi, zero), vx3)));

        bytes = _mm_loadu_si128((const __m128i *)rb1[bi].qs);
        lo = _mm_and_si128(bytes, mask0f);
        hi = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask0f);
        __m128i p1 = _mm_add_epi32(
            _mm_add_epi32(_mm_madd_epi16(_mm_unpacklo_epi8(lo, zero), vx0),
                          _mm_madd_epi16(_mm_unpackhi_epi8(lo, zero), vx1)),
            _mm_add_epi32(_mm_madd_epi16(_mm_unpacklo_epi8(hi, zero), vx2),
                          _mm_madd_epi16(_mm_unpackhi_epi8(hi, zero), vx3)));

        bytes = _mm_loadu_si128((const __m128i *)rb2[bi].qs);
        lo = _mm_and_si128(bytes, mask0f);
        hi = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask0f);
        __m128i p2 = _mm_add_epi32(
            _mm_add_epi32(_mm_madd_epi16(_mm_unpacklo_epi8(lo, zero), vx0),
                          _mm_madd_epi16(_mm_unpackhi_epi8(lo, zero), vx1)),
            _mm_add_epi32(_mm_madd_epi16(_mm_unpacklo_epi8(hi, zero), vx2),
                          _mm_madd_epi16(_mm_unpackhi_epi8(hi, zero), vx3)));

        bytes = _mm_loadu_si128((const __m128i *)rb3[bi].qs);
        lo = _mm_and_si128(bytes, mask0f);
        hi = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask0f);
        __m128i p3 = _mm_add_epi32(
            _mm_add_epi32(_mm_madd_epi16(_mm_unpacklo_epi8(lo, zero), vx0),
                          _mm_madd_epi16(_mm_unpackhi_epi8(lo, zero), vx1)),
            _mm_add_epi32(_mm_madd_epi16(_mm_unpacklo_epi8(hi, zero), vx2),
                          _mm_madd_epi16(_mm_unpackhi_epi8(hi, zero), vx3)));

        __m128i t0   = _mm_unpacklo_epi32(p0, p1);
        __m128i t1   = _mm_unpackhi_epi32(p0, p1);
        __m128i t2   = _mm_unpacklo_epi32(p2, p3);
        __m128i t3   = _mm_unpackhi_epi32(p2, p3);
        __m128i s01  = _mm_add_epi32(t0, t1);
        __m128i s23  = _mm_add_epi32(t2, t3);
        __m128i sums = _mm_add_epi32(_mm_unpacklo_epi64(s01, s23),
                                     _mm_unpackhi_epi64(s01, s23));
        sums = _mm_sub_epi32(sums, _mm_set1_epi32(xb[bi].sum8));

        __m128 vf  = _mm_cvtepi32_ps(sums);
        __m128 vd  = hope_fp16_to_fp32_x4_sse2(rb0[bi].d_f16, rb1[bi].d_f16,
                                               rb2[bi].d_f16, rb3[bi].d_f16);
        __m128 vsc = _mm_mul_ps(vd, _mm_set1_ps(xb[bi].d));
        facc = _mm_add_ps(facc, _mm_mul_ps(vf, vsc));
    }

    if (add_to_y) facc = _mm_add_ps(_mm_loadu_ps(y + r), facc);
    _mm_storeu_ps(y + r, facc);

#else
    float v0 = q4_dot_row_scalar(rb0, xb, nb);
    float v1 = q4_dot_row_scalar(rb1, xb, nb);
    float v2 = q4_dot_row_scalar(rb2, xb, nb);
    float v3 = q4_dot_row_scalar(rb3, xb, nb);
    y[r + 0] = add_to_y ? (y[r + 0] + v0) : v0;
    y[r + 1] = add_to_y ? (y[r + 1] + v1) : v1;
    y[r + 2] = add_to_y ? (y[r + 2] + v2) : v2;
    y[r + 3] = add_to_y ? (y[r + 3] + v3) : v3;
#endif
}

void q4_matvec(const Q4Matrix *m, const Q8ActBlock *xb,
               float *y, int add_to_y, int use_omp) {
    const int rows = m->rows;
    const int cols = m->cols;
    const int nb   = m->n_blocks;
    const int n4   = rows & ~3;
#ifdef _OPENMP
    if (use_omp && (size_t)rows * (size_t)cols >= HOPE_MATVEC_OMP_MIN_ELEMS) {
        int r;
        #pragma omp parallel for schedule(static)
        for (r = 0; r < n4; r += 4) {
            q4_matvec_4rows(m, r, xb, y, add_to_y);
        }
    } else
#endif
    {
        (void)cols;
        (void)use_omp;
        for (int r = 0; r < n4; r += 4) {
            q4_matvec_4rows(m, r, xb, y, add_to_y);
        }
    }
    for (int r = n4; r < rows; r++) {
        float v = q4_dot_row_scalar(m->blocks + (size_t)r * (size_t)nb, xb, nb);
        y[r] = add_to_y ? (y[r] + v) : v;
    }
}

void q4_dequant_row(const Q4Matrix *m, int row, float *dst_fp32) {
    const int cols = m->cols;
    const int nb   = m->n_blocks;
    const Q4Block *rb = m->blocks + (size_t)row * (size_t)nb;

    for (int bi = 0; bi < nb; bi++) {
        const float d = hope_fp16_to_fp32(rb[bi].d_f16);
        const uint8_t *qs = rb[bi].qs;
        const int base = bi * Q4_BLK;
        if (base + Q4_BLK <= cols) {
            for (int j = 0; j < 16; j++) {
                uint8_t byte = qs[j];
                dst_fp32[base + j]      = (float)((int)(byte & 0x0Fu) - 8) * d;
                dst_fp32[base + j + 16] = (float)((int)(byte >> 4)    - 8) * d;
            }
        } else {
            for (int j = 0; j < 16; j++) {
                uint8_t byte = qs[j];
                if (base + j < cols) {
                    dst_fp32[base + j] = (float)((int)(byte & 0x0Fu) - 8) * d;
                }
                if (base + j + 16 < cols) {
                    dst_fp32[base + j + 16] = (float)((int)(byte >> 4) - 8) * d;
                }
            }
        }
    }
}

int q4_matrix_save(const Q4Matrix *m, FILE *fp) {
    int32_t hdr[2] = { (int32_t)m->rows, (int32_t)m->cols };
    size_t n = (size_t)m->rows * (size_t)m->n_blocks;
    int ok = 1;
    ok &= (fwrite(hdr, sizeof(int32_t), 2, fp) == 2);
    ok &= (fwrite(m->blocks, sizeof(Q4Block), n, fp) == n);
    return ok ? 0 : -1;
}

int q4_matrix_load(Q4Matrix *m, FILE *fp) {
    int32_t hdr[2] = {0, 0};
    if (fread(hdr, sizeof(int32_t), 2, fp) != 2) return -1;
    if (q4_matrix_init_empty(m, (int)hdr[0], (int)hdr[1]) != 0) return -1;
    size_t n = (size_t)m->rows * (size_t)m->n_blocks;
    if (fread(m->blocks, sizeof(Q4Block), n, fp) != n) {
        q4_matrix_free(m);
        return -1;
    }
    return 0;
}
