#include "hope/common.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#  define WIN32_LEAN_AND_MEAN
#  include <windows.h>
#  include <psapi.h>
#else
#  include <time.h>
#  include <sys/resource.h>
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static uint64_t splitmix64_next(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline uint64_t rotl64(uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

void hope_rng_seed(HopeRng *rng, uint64_t seed) {
    uint64_t x = seed;
    rng->s[0] = splitmix64_next(&x);
    rng->s[1] = splitmix64_next(&x);
    rng->s[2] = splitmix64_next(&x);
    rng->s[3] = splitmix64_next(&x);
}

uint64_t hope_rng_next_u64(HopeRng *rng) {
    const uint64_t result = rotl64(rng->s[1] * 5ULL, 7) * 9ULL;
    const uint64_t t = rng->s[1] << 17;
    rng->s[2] ^= rng->s[0];
    rng->s[3] ^= rng->s[1];
    rng->s[1] ^= rng->s[2];
    rng->s[0] ^= rng->s[3];
    rng->s[2] ^= t;
    rng->s[3] = rotl64(rng->s[3], 45);
    return result;
}

double hope_rng_uniform(HopeRng *rng) {
    return (double)(hope_rng_next_u64(rng) >> 11) * (1.0 / 9007199254740992.0);
}

float hope_rng_uniform_f(HopeRng *rng) {
    return (float)hope_rng_uniform(rng);
}

double hope_rng_normal(HopeRng *rng) {
    double u1 = hope_rng_uniform(rng);
    double u2 = hope_rng_uniform(rng);
    if (u1 < 1e-12) u1 = 1e-12;
    return sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2);
}

float hope_rng_normal_f(HopeRng *rng) {
    return (float)hope_rng_normal(rng);
}

double hope_time_sec(void) {
#ifdef _WIN32
    static LARGE_INTEGER freq = {0};
    LARGE_INTEGER counter;
    if (freq.QuadPart == 0) {
        QueryPerformanceFrequency(&freq);
    }
    QueryPerformanceCounter(&counter);
    return (double)counter.QuadPart / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
#endif
}

double hope_peak_rss_mb(void) {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc;
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        return (double)pmc.PeakWorkingSetSize / (1024.0 * 1024.0);
    }
    return 0.0;
#else
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
#ifdef __APPLE__
        return (double)ru.ru_maxrss / (1024.0 * 1024.0);
#else
        return (double)ru.ru_maxrss / 1024.0;
#endif
    }
    return 0.0;
#endif
}

float hope_sigmoid_f(float x) {
    if (x >= 0.0f) {
        float e = expf(-x);
        return 1.0f / (1.0f + e);
    }
    float e = expf(x);
    return e / (1.0f + e);
}

double hope_sigmoid_d(double x) {
    if (x >= 0.0) {
        double e = exp(-x);
        return 1.0 / (1.0 + e);
    }
    double e = exp(x);
    return e / (1.0 + e);
}

void hope_softmax_f(const float *logits, float *probs, int n) {
    float max_v = logits[0];
    for (int i = 1; i < n; i++) {
        if (logits[i] > max_v) max_v = logits[i];
    }
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        float e = expf(logits[i] - max_v);
        probs[i] = e;
        sum += e;
    }
    float inv_sum = 1.0f / (sum > 1e-30f ? sum : 1e-30f);
    for (int i = 0; i < n; i++) {
        probs[i] *= inv_sum;
    }
}

void hope_l2_normalize_f(float *v, int n, float eps) {
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += v[i] * v[i];
    float inv = 1.0f / sqrtf(ss + eps);
    for (int i = 0; i < n; i++) v[i] *= inv;
}

void hope_rmsnorm_fwd_f(const float *x, const float *scale, float *y, float *inv_rms_out, int d, float eps) {
    float ss = 0.0f;
    for (int i = 0; i < d; i++) ss += x[i] * x[i];
    float inv_rms = 1.0f / sqrtf(ss / (float)d + eps);
    if (inv_rms_out) *inv_rms_out = inv_rms;
    for (int i = 0; i < d; i++) {
        y[i] = x[i] * inv_rms * (scale ? scale[i] : 1.0f);
    }
}

void hope_rmsnorm_bwd_f(const float *x, const float *scale, float inv_rms,
                        const float *dy, float *dx, float *dscale, int d) {
    float dot = 0.0f;
    for (int i = 0; i < d; i++) {
        float s = scale ? scale[i] : 1.0f;
        float gy = dy[i] * s;
        dot += gy * x[i];
        if (dscale) dscale[i] += dy[i] * x[i] * inv_rms;
    }
    float coeff = (dot * inv_rms * inv_rms) / (float)d;
    for (int i = 0; i < d; i++) {
        float s = scale ? scale[i] : 1.0f;
        dx[i] = (dy[i] * s - x[i] * coeff) * inv_rms;
    }
}

bool hope_has_nan_f(const float *v, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (!isfinite(v[i])) return true;
    }
    return false;
}

void hope_adamw_step_f(float *params, const float *grads, float *m, float *v,
                       size_t n, const HopeAdamWConfig *cfg, bool apply_decay) {
    float b1 = cfg->beta1;
    float b2 = cfg->beta2;
    float bc1 = 1.0f - powf(b1, (float)cfg->step);
    float bc2 = 1.0f - powf(b2, (float)cfg->step);
    float step_size = cfg->lr / (bc1 > 1e-12f ? bc1 : 1e-12f);
    float inv_sqrt_bc2 = 1.0f / sqrtf(bc2 > 1e-12f ? bc2 : 1e-12f);
    float wd = apply_decay ? cfg->weight_decay : 0.0f;

    float scale = 1.0f;
    if (cfg->grad_clip > 0.0f) {
        double norm2 = 0.0;
        for (size_t i = 0; i < n; i++) {
            norm2 += (double)grads[i] * (double)grads[i];
        }
        double norm = sqrt(norm2);
        if (norm > (double)cfg->grad_clip) {
            scale = (float)((double)cfg->grad_clip / norm);
        }
    }

    for (size_t i = 0; i < n; i++) {
        float g = grads[i] * scale;
        m[i] = b1 * m[i] + (1.0f - b1) * g;
        v[i] = b2 * v[i] + (1.0f - b2) * g * g;
        float denom = sqrtf(v[i]) * inv_sqrt_bc2 + cfg->eps;
        params[i] -= cfg->lr * wd * params[i] + step_size * (m[i] / denom);
    }
}
