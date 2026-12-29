#ifndef HOPE_QUANT_H
#define HOPE_QUANT_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Gate-Safe Pure-C11 SIMD Quantization (Q8_0 & Q4_0)
 *
 *   Used for the ~96% bulk linear weights (SwiGLU W_a/W_b/W_out/W_skip, Delta
 *   W_q/W_k/W_v/W_o/W_gate/W_up/W_down, and tied E).
 *   Recurrence gates (W_g, W_i, W_w, U_re, U_im, W_beta), Conv1D, RMSNorm, and
 *   all biases remain strictly FP32 so long-horizon exponential decay never degrades.
 *
 *   Q8_0: Per-row symmetric INT8 (8.0 bits/weight + 1 FP32 scale/row), SSE2.
 *   Q4_0: Block-32 4-bit (4.5 bits/weight: 1 FP16 scale + 16 packed bytes = 18 B / 32 w),
 *         with AVX2, ARM NEON, pure SSE2, and portable C11 scalar paths.
 */

/* ============================================================================
 * IEEE-754 FP16 <-> FP32 helpers (strict-aliasing safe, zero UB)
 * ============================================================================ */
uint16_t hope_fp32_to_fp16(float f);
float    hope_fp16_to_fp32(uint16_t h);

/* ============================================================================
 * Q8_0 (Per-Row Symmetric INT8)
 * ============================================================================ */
typedef struct {
    int     rows;
    int     cols;
    int8_t *q;       /* [rows * cols] symmetric int8 in [-127, 127] */
    float  *scales;  /* [rows] per-row scale = max_abs / 127.0f */
} Q8Matrix;

int   q8_matrix_init_empty(Q8Matrix *m, int rows, int cols);
int   q8_matrix_quantize(Q8Matrix *dst, const float *src_fp32, int rows, int cols);
void  q8_matrix_free(Q8Matrix *m);

/* Dynamic per-vector symmetric quantization for activation input x */
void  q8_quantize_vec(const float *x, int n, int8_t *xq, float *x_scale);
void  q8_quantize_vec_i16(const float *x, int n, int16_t *x16, float *x_scale);

/* Pure SSE2 int8 x int8 -> int32 dot product (returns float(sum) * w_scale * x_scale) */
int32_t q8_dot_i8_raw(const int8_t *w, const int8_t *x, int n);

/* High-throughput 4-row blocked pure-SSE2 matvec: y[r] = (add ? y[r] : 0) + (W_q[r] . x16) * sc */
void  q8_matvec_i16(const Q8Matrix *m, const int16_t *x16, float x_scale,
                    float *y, int add_to_y, int use_omp);

static inline float q8_matvec_row(const Q8Matrix *m, int row,
                                  const int8_t *xq, float x_scale) {
    int32_t acc = q8_dot_i8_raw(m->q + (size_t)row * (size_t)m->cols, xq, m->cols);
    return (float)acc * (m->scales[row] * x_scale);
}

/* Dequantize a single row (e.g. embedding lookup E[tok]) into FP32 */
void  q8_dequant_row(const Q8Matrix *m, int row, float *dst_fp32);

/* Binary serialization for HOPECOR6/7 Q8_0 checkpoints */
int   q8_matrix_save(const Q8Matrix *m, FILE *fp);
int   q8_matrix_load(Q8Matrix *m, FILE *fp);

/* ============================================================================
 * Q4_0 (llama.cpp-grade Block-32 4-bit: 18 bytes / 32 weights = 4.5 bits/w)
 * ============================================================================ */
#define Q4_BLK 32

typedef struct {
    uint16_t d_f16;   /* IEEE-754 fp16 block scale */
    uint8_t  qs[16];  /* split-half nibbles: qs[j] = (q[j] & 0x0F) | ((q[j+16] & 0x0F) << 4) */
} Q4Block;

typedef struct {
    int      rows;
    int      cols;
    int      n_blocks; /* (cols + 31) / 32 per row */
    Q4Block *blocks;   /* [rows * n_blocks] */
} Q4Matrix;

typedef struct {
    float   d;         /* block activation scale = max_abs / 127.0f */
    int32_t sum8;      /* 8 * sum(q[0..31]) for zero-offset inner loop */
    int16_t q[Q4_BLK]; /* quantized activation lanes in [-127, 127] */
} Q8ActBlock;

int   q4_matrix_init_empty(Q4Matrix *m, int rows, int cols);
int   q4_matrix_quantize(Q4Matrix *dst, const float *src_fp32, int rows, int cols);
int   q4_matrix_from_q8(Q4Matrix *dst, const Q8Matrix *src_q8);
void  q4_matrix_free(Q4Matrix *m);

/* Dynamic block-32 activation quantization (precomputes sum8 = 8 * sum(q)) */
void  q4_quantize_vec_blocks(const float *x, int cols, Q8ActBlock *xb);

/* High-throughput 4-row blocked Q4_0 matvec (AVX2 / ARM NEON / SSE2 / scalar) */
void  q4_matvec(const Q4Matrix *m, const Q8ActBlock *xb,
                float *y, int add_to_y, int use_omp);

/* Portable scalar reference matvec (exposed for exact SIMD parity verification) */
void  q4_matvec_scalar(const Q4Matrix *m, const Q8ActBlock *xb,
                       float *y, int add_to_y);

/* Dequantize a single row into FP32 (writes exactly m->cols floats) */
void  q4_dequant_row(const Q4Matrix *m, int row, float *dst_fp32);

/* Binary serialization for HOPECOR6/7 Q4_0 checkpoints */
int   q4_matrix_save(const Q4Matrix *m, FILE *fp);
int   q4_matrix_load(Q4Matrix *m, FILE *fp);

#ifdef __cplusplus
}
#endif

#endif /* HOPE_QUANT_H */
