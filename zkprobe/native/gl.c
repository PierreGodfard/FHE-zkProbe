/* Goldilocks (p = 2^64 - 2^32 + 1) hot loops in plain C, unsigned __int128
 * products, OpenMP.  Extension field E = F_p[X]/(X^2 - 7), stored as
 * consecutive uint64 pairs (c0, c1).  All inputs must be canonical (< p);
 * all outputs are canonical.  Semantics match zkprobe/cuda/reference.py. */
#include <stdint.h>
#include <stdlib.h>
#include <omp.h>

typedef uint64_t u64;
typedef unsigned __int128 u128;
#define P 0xFFFFFFFF00000001ULL
#define EPS 0xFFFFFFFFULL

static inline u64 canon(u64 x) { return x >= P ? x - P : x; }

/* x mod p, using 2^64 = 2^32 - 1 and 2^96 = -1 (mod p).  Canonical output. */
static inline u64 red128(u128 x) {
    u64 lo = (u64)x, hi = (u64)(x >> 64);
    u64 hh = hi >> 32, hl = hi & EPS, t0, r;
    if (__builtin_sub_overflow(lo, hh, &t0)) t0 -= EPS;
    u64 t1 = hl * EPS;
    if (__builtin_add_overflow(t0, t1, &r)) r += EPS;
    return canon(r);
}
static inline u64 mulp(u64 a, u64 b) { return red128((u128)a * b); }
static inline u64 addp(u64 a, u64 b) {
    u64 s;
    if (__builtin_add_overflow(a, b, &s)) s += EPS;
    return canon(s);
}
static inline u64 subp(u64 a, u64 b) { return a >= b ? a - b : a - b + P; }

/* Lazy accumulator for sums of 128-bit products: low and high words are
 * summed separately in 128 bits (exact for up to 2^64 terms). */
typedef struct { u128 lo, hi; } acc_t;
static inline void acc_add(acc_t *a, u128 x) { a->lo += (u64)x; a->hi += (u64)(x >> 64); }
static inline u64 acc_fin(acc_t a) {
    /* total = lo + hi * 2^64 */
    return addp(red128(a.lo), mulp(red128(a.hi), EPS));
}

void gl_set_threads(int t) { omp_set_num_threads(t); }
int gl_max_threads(void) { return omp_get_max_threads(); }

/* out[i] = sum_k g[k] * A[i,k];  A: d x n row-major, g: ext[n], out: ext[d] */
void gl_row_combine(const u64 *A, const u64 *g, u64 *out, size_t d, size_t n) {
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < d; i++) {
        const u64 *row = A + i * n;
        acc_t s0 = {0, 0}, s1 = {0, 0};
        for (size_t k = 0; k < n; k++) {
            u64 a = row[k];
            acc_add(&s0, (u128)a * g[2 * k]);
            acc_add(&s1, (u128)a * g[2 * k + 1]);
        }
        out[2 * i] = acc_fin(s0);
        out[2 * i + 1] = acc_fin(s1);
    }
}

/* out[k] = sum_i x[i] * A[i,k];  A: d x n row-major, x: [d], out: [n] */
void gl_matvec_t(const u64 *A, const u64 *x, u64 *out, size_t d, size_t n) {
    #pragma omp parallel
    {
        int nt = omp_get_num_threads(), id = omp_get_thread_num();
        size_t k0 = n * (size_t)id / nt, k1 = n * (size_t)(id + 1) / nt, w = k1 - k0;
        if (w) {
            acc_t *acc = (acc_t *)calloc(w, sizeof(acc_t));
            for (size_t i = 0; i < d; i++) {
                const u64 *row = A + i * n + k0;
                u64 xi = x[i];
                for (size_t k = 0; k < w; k++) acc_add(&acc[k], (u128)xi * row[k]);
            }
            for (size_t k = 0; k < w; k++) out[k0 + k] = acc_fin(acc[k]);
            free(acc);
        }
    }
}

/* f: base[2m], g: ext[2m]; out: 3 ext values h(0), h(1), h(2) (6 words) */
void gl_sumcheck_round_base_ext(const u64 *f, const u64 *g, u64 *out, size_t m) {
    u64 res[6] = {0, 0, 0, 0, 0, 0};
    #pragma omp parallel
    {
        acc_t s[6] = {{0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}};
        #pragma omp for schedule(static) nowait
        for (size_t j = 0; j < m; j++) {
            u64 a = f[2 * j], b = f[2 * j + 1];
            u64 c0 = g[4 * j], c1 = g[4 * j + 1], d0 = g[4 * j + 2], d1 = g[4 * j + 3];
            u64 f2 = subp(addp(b, b), a);
            u64 g20 = subp(addp(d0, d0), c0), g21 = subp(addp(d1, d1), c1);
            acc_add(&s[0], (u128)a * c0);  acc_add(&s[1], (u128)a * c1);
            acc_add(&s[2], (u128)b * d0);  acc_add(&s[3], (u128)b * d1);
            acc_add(&s[4], (u128)f2 * g20); acc_add(&s[5], (u128)f2 * g21);
        }
        #pragma omp critical
        for (int t = 0; t < 6; t++) res[t] = addp(res[t], acc_fin(s[t]));
    }
    for (int t = 0; t < 6; t++) out[t] = res[t];
}

/* out[j] = f[2j] + r * (f[2j+1] - f[2j]);  f: ext[2m], r: ext, out: ext[m] */
void gl_fold_ext(const u64 *f, const u64 *r, u64 *out, size_t m) {
    u64 r0 = r[0], r1 = r[1];
    #pragma omp parallel for schedule(static)
    for (size_t j = 0; j < m; j++) {
        u64 a0 = f[4 * j], a1 = f[4 * j + 1];
        u64 e0 = subp(f[4 * j + 2], a0), e1 = subp(f[4 * j + 3], a1);
        /* (e0 + e1 X)(r0 + r1 X) = e0 r0 + 7 e1 r1 + (e0 r1 + e1 r0) X */
        u64 t0 = addp(mulp(e0, r0), mulp(7, mulp(e1, r1)));
        u64 t1 = addp(mulp(e0, r1), mulp(e1, r0));
        out[2 * j] = addp(a0, t0);
        out[2 * j + 1] = addp(a1, t1);
    }
}
