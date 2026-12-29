#ifndef HOPE_COMMON_H
#define HOPE_COMMON_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Deterministic xoshiro256** PRNG seeded via splitmix64 */
typedef struct {
    uint64_t s[4];
} HopeRng;

void     hope_rng_seed(HopeRng *rng, uint64_t seed);
uint64_t hope_rng_next_u64(HopeRng *rng);
double   hope_rng_uniform(HopeRng *rng);        /* [0, 1) */
float    hope_rng_uniform_f(HopeRng *rng);      /* [0, 1) */
double   hope_rng_normal(HopeRng *rng);         /* N(0, 1) Box-Muller */
float    hope_rng_normal_f(HopeRng *rng);       /* N(0, 1) */

/* Wall-clock timer (seconds) & Peak RSS memory (MB) */
double   hope_time_sec(void);
double   hope_peak_rss_mb(void);

/* Core math helpers */
float    hope_sigmoid_f(float x);
double   hope_sigmoid_d(double x);
void     hope_softmax_f(const float *logits, float *probs, int n);
void     hope_l2_normalize_f(float *v, int n, float eps);
void     hope_rmsnorm_fwd_f(const float *x, const float *scale, float *y, float *inv_rms_out, int d, float eps);
void     hope_rmsnorm_bwd_f(const float *x, const float *scale, float inv_rms,
                            const float *dy, float *dx, float *dscale, int d);

/* NaN / Inf check */
bool     hope_has_nan_f(const float *v, size_t n);

/* AdamW parameter update */
typedef struct {
    float lr;
    float beta1;
    float beta2;
    float eps;
    float weight_decay;
    float grad_clip;
    uint64_t step;
} HopeAdamWConfig;

void     hope_adamw_step_f(float *params, const float *grads, float *m, float *v,
                           size_t n, const HopeAdamWConfig *cfg, bool apply_decay);

#ifdef __cplusplus
}
#endif

#endif /* HOPE_COMMON_H */
