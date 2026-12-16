#ifndef ZKPROBE_CUDA_GOLDILOCKS_CUH
#define ZKPROBE_CUDA_GOLDILOCKS_CUH

// Self-contained for NVRTC. In a host build, execute each parallel phase as a loop.
#if defined(__CUDACC__) || defined(__CUDACC_RTC__)
#define ZKP_INLINE __device__ __forceinline__
#define ZKP_KERNEL extern "C" __global__ void
#define ZKP_FOR(i, n) for (F i = F(blockIdx.x) * blockDim.x + threadIdx.x; \
                           i < (n); i += F(gridDim.x) * blockDim.x)
#define ZKP_BLOCKS(b, n) for (F b = blockIdx.x; b < (n); b += gridDim.x)
#define ZKP_LANES(t, n) for (unsigned t = threadIdx.x; t < (n); t += blockDim.x)
#define ZKP_SHARED __shared__
#define ZKP_SYNC() __syncthreads()
#else
#define ZKP_INLINE inline
#define ZKP_KERNEL inline void
#define ZKP_FOR(i, n) for (F i = 0; i < (n); ++i)
#define ZKP_BLOCKS(b, n) for (F b = 0; b < (n); ++b)
#define ZKP_LANES(t, n) for (unsigned t = 0; t < (n); ++t)
#define ZKP_SHARED
#define ZKP_SYNC() ((void)0)
#endif

namespace goldilocks {
using F = unsigned long long;
struct E { F a, b; };
static_assert(sizeof(F) == 8 && sizeof(E) == 16, "expected consecutive uint64 pairs");
constexpr F P = 0xffffffff00000001ULL;
constexpr F EPS = 0xffffffffULL;  // 2^64 mod P

// Inputs to field operations are canonical. After carry correction the largest
// possible sum is 2(P-1) - P = P-2, so no second subtraction is needed.
ZKP_INLINE F add(F a, F b) {
    F s = a + b;
    if (s < a) return s + EPS;
    return s >= P ? s - P : s;
}
ZKP_INLINE F sub(F a, F b) {
    F d = a - b;
    return a < b ? d - EPS : d;
}
ZKP_INLINE F neg(F a) { return a ? P - a : 0; }

// Reduce lo + 2^64 hi for arbitrary words. 2^96 = -1 mod P, and
// (hi mod 2^32) * EPS fits in one word and is strictly less than P.
ZKP_INLINE F reduce(F lo, F hi) {
    F low = lo >= P ? lo - P : lo;
    return add(sub(low, hi >> 32), (hi & EPS) * EPS);
}
ZKP_INLINE F mul(F a, F b) {
#if defined(__CUDACC__) || defined(__CUDACC_RTC__)
    return reduce(a * b, __umul64hi(a, b));
#else
    unsigned __int128 product = static_cast<unsigned __int128>(a) * b;
    return reduce(F(product), F(product >> 64));
#endif
}
ZKP_INLINE E add(E x, E y) { return {add(x.a, y.a), add(x.b, y.b)}; }
ZKP_INLINE E sub(E x, E y) { return {sub(x.a, y.a), sub(x.b, y.b)}; }
ZKP_INLINE E mul(E x, F y) { return {mul(x.a, y), mul(x.b, y)}; }
ZKP_INLINE E mul(E x, E y) {
    return {add(mul(x.a, y.a), mul(7, mul(x.b, y.b))),
            add(mul(x.a, y.b), mul(x.b, y.a))};
}
ZKP_INLINE E fold(F a, F b, E r) { return add(E{a, 0}, mul(r, sub(b, a))); }
ZKP_INLINE E fold(E a, E b, E r) { return add(a, mul(r, sub(b, a))); }

ZKP_KERNEL zk_add_base(const F* a, const F* b, F* out, F n) {
    ZKP_FOR(i, n) out[i] = add(a[i], b[i]);
}
ZKP_KERNEL zk_sub_base(const F* a, const F* b, F* out, F n) {
    ZKP_FOR(i, n) out[i] = sub(a[i], b[i]);
}
ZKP_KERNEL zk_mul_base(const F* a, const F* b, F* out, F n) {
    ZKP_FOR(i, n) out[i] = mul(a[i], b[i]);
}
ZKP_KERNEL zk_mul_ext(const E* a, const E* b, E* out, F n) {
    ZKP_FOR(i, n) out[i] = mul(a[i], b[i]);
}
ZKP_KERNEL zk_mul_ext_base(const E* a, const F* b, E* out, F n) {
    ZKP_FOR(i, n) out[i] = mul(a[i], b[i]);
}
ZKP_KERNEL zk_fold_base(const F* f, const E* r, E* out, F m) {
    ZKP_FOR(i, m) out[i] = fold(f[2*i], f[2*i+1], r[0]);
}
ZKP_KERNEL zk_fold_ext(const E* f, const E* r, E* out, F m) {
    ZKP_FOR(i, m) out[i] = fold(f[2*i], f[2*i+1], r[0]);
}

// All reduction launches use BLOCK threads. The host finishes every lane
// of one phase before starting the next phase, just like a block barrier.
constexpr unsigned BLOCK = 256;
struct Round { E h0, h1, h2; };
static_assert(sizeof(Round) == 3 * sizeof(E), "packed sumcheck triples");

ZKP_INLINE Round add(Round a, Round b) {
    return {add(a.h0, b.h0), add(a.h1, b.h1), add(a.h2, b.h2)};
}
template<class T>
ZKP_INLINE void reduce_block(T* sums) {
    ZKP_SYNC();
    for (unsigned step = BLOCK / 2; step; step /= 2) {
        ZKP_LANES(t, step) sums[t] = add(sums[t], sums[t + step]);
        ZKP_SYNC();
    }
}
template<class T>
ZKP_INLINE Round products(T f0, T f1, E g0, E g1) {
    T f2 = add(f1, sub(f1, f0));
    E g2 = add(g1, sub(g1, g0));
    return {mul(g0, f0), mul(g1, f1), mul(g2, f2)};
}
template<class T>
ZKP_INLINE void round_blocks(const T* f, const E* g, Round* partial, F m, F blocks) {
    ZKP_SHARED Round sums[BLOCK];
    ZKP_BLOCKS(b, blocks) {
        ZKP_LANES(t, BLOCK) {
            Round acc{};
            for (F j = b * BLOCK + t; j < m; j += blocks * BLOCK) {
                F i = 2 * j;
                acc = add(acc, products(f[i], f[i+1], g[i], g[i+1]));
            }
            sums[t] = acc;
        }
        reduce_block(sums);
        ZKP_LANES(t, 1u) partial[b] = sums[0];
        ZKP_SYNC();
    }
}
ZKP_KERNEL zk_sumcheck_round_base_ext(const F* f, const E* g, Round* partial,
                                      F m, F blocks) {
    round_blocks(f, g, partial, m, blocks);
}
ZKP_KERNEL zk_sumcheck_round_ext_ext(const E* f, const E* g, Round* partial,
                                     F m, F blocks) {
    round_blocks(f, g, partial, m, blocks);
}
// Launch one block. Each lane may own several first-pass partials.
ZKP_KERNEL zk_sumcheck_finish(const Round* partial, E* out, F blocks) {
    ZKP_SHARED Round sums[BLOCK];
    ZKP_LANES(t, BLOCK) {
        Round acc{};
        for (F b = t; b < blocks; b += BLOCK) acc = add(acc, partial[b]);
        sums[t] = acc;
    }
    reduce_block(sums);
    ZKP_LANES(t, 1u) {
        out[0] = sums[0].h0;
        out[1] = sums[0].h1;
        out[2] = sums[0].h2;
    }
}

// For a tall matrix, compute several partial vectors concurrently. Adjacent
// threads within a slice read consecutive columns of the same matrix row.
ZKP_KERNEL zk_matvec_t(const F* A, const F* x, F* partial, F d, F n, F slices) {
    ZKP_FOR(j, n * slices) {
        F k = j % n;
        F acc = 0;
        for (F i = j / n; i < d; i += slices) acc = add(acc, mul(x[i], A[i*n + k]));
        partial[j] = acc;
    }
}
ZKP_KERNEL zk_matvec_finish(const F* partial, F* out, F n, F slices) {
    ZKP_FOR(k, n) {
        F acc = 0;
        for (F i = 0; i < slices; ++i) acc = add(acc, partial[i*n + k]);
        out[k] = acc;
    }
}
ZKP_KERNEL zk_row_combine(const F* A, const E* g, E* out, F d, F n) {
    ZKP_SHARED E sums[BLOCK];
    ZKP_BLOCKS(i, d) {
        ZKP_LANES(t, BLOCK) {
            E acc{};
            for (F k = t; k < n; k += BLOCK) acc = add(acc, mul(g[k], A[i*n + k]));
            sums[t] = acc;
        }
        reduce_block(sums);
        ZKP_LANES(t, 1u) out[i] = sums[0];
        ZKP_SYNC();
    }
}

// Starting from [1], add a new most significant bit at each launch. The
// lower half gets (1-r)*old and the new upper half gets r*old.
ZKP_KERNEL zk_eq_expand(const E* r, E* out, F bit) {
    F n = F(1) << bit;
    ZKP_FOR(i, n) {
        E old = out[i];
        E upper = mul(old, r[bit]);
        out[i+n] = upper;
        out[i] = sub(old, upper);
    }
}

// Negacyclic transform at psi^(2k+1) in natural order. powers[i] = psi^i
// (or psi^-i for the inverse). Twist by psi^i before the cyclic forward
// transform. Untwist by psi^-i after the normalized inverse.
ZKP_INLINE F reverse_bits(F i, F bits) {
    F result = 0;
    for (F j = 0; j < bits; ++j) {
        result = (result << 1) | (i & 1);
        i >>= 1;
    }
    return result;
}
ZKP_KERNEL zk_ntt_prepare(const F* input, const F* powers, F* work,
                          F total, F bits, F inverse) {
    F mask = (F(1) << bits) - 1;
    ZKP_FOR(i, total) {
        F j = i & mask;
        work[i - j + reverse_bits(j, bits)] = inverse ? input[i] : mul(input[i], powers[j]);
    }
}
// Zero-pad coefficient rows and bit-reverse in one pass for the cyclic NTT.
ZKP_KERNEL zk_rs_prepare(const F* input, F* work, F total, F cols, F bits) {
    F n = F(1) << bits;
    ZKP_FOR(i, total) {
        F col = i & (n - 1);
        F row = i >> bits;
        work[row * n + reverse_bits(col, bits)] =
            col < cols ? input[row * cols + col] : F(0);
    }
}
// Each butterfly owns two disjoint entries. Successive stages are separate
// launches on the same stream, providing the required grid-wide barrier.
ZKP_KERNEL zk_ntt_stage(F* work, const F* powers, F total, F power_stride, F span) {
    ZKP_FOR(i, total / 2) {
        F j = i & (span - 1);
        F left = 2*i - j;
        F u = work[left];
        F v = mul(work[left + span], powers[j * power_stride]);
        work[left] = add(u, v);
        work[left + span] = sub(u, v);
    }
}
ZKP_KERNEL zk_ntt_finish(F* work, const F* powers, F total, F n, F inv_n) {
    ZKP_FOR(i, total) work[i] = mul(mul(work[i], powers[i & (n - 1)]), inv_n);
}

}  // namespace goldilocks

#undef ZKP_FOR
#undef ZKP_BLOCKS
#undef ZKP_LANES
#undef ZKP_SHARED
#undef ZKP_SYNC
#undef ZKP_INLINE
#undef ZKP_KERNEL
#endif  // ZKPROBE_CUDA_GOLDILOCKS_CUH
