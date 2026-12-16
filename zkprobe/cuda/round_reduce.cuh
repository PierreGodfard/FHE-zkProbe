#ifndef ZKPROBE_ROUND_REDUCE_CUH
#define ZKPROBE_ROUND_REDUCE_CUH
#include "goldilocks.cuh"

#if defined(__CUDACC__) || defined(__CUDACC_RTC__)
#define PROBE_DEVICE __device__ __forceinline__
#define PROBE_KERNEL extern "C" __global__ void
#define PROBE_FOR(i,n) for (F i = F(blockIdx.x)*blockDim.x + threadIdx.x; i < (n); i += F(gridDim.x)*blockDim.x)
#define PROBE_SHARED __shared__
#define PROBE_SYNC() __syncthreads()
#define PROBE_LANES(t,n) for (unsigned t = threadIdx.x; t < (n); t += blockDim.x)
#define PROBE_BLOCKS(b,n) for (unsigned b = blockIdx.x; b < (n); b += gridDim.x)
#else
#define PROBE_DEVICE inline
#define PROBE_KERNEL inline void
#define PROBE_FOR(i,n) for (F i = 0; i < (n); ++i)
#define PROBE_SHARED
#define PROBE_SYNC() ((void)0)
#define PROBE_LANES(t,n) for (unsigned t = 0; t < (n); ++t)
#define PROBE_BLOCKS(b,n) for (unsigned b = 0; b < (n); ++b)
#endif

namespace probe {
using namespace goldilocks;

// Each block publishes its partial before taking a ticket. Only the last
// block reduces the partials. The counter belongs to this invocation, so
// independent streams need neither a global barrier nor a shared symbol.
template<int K>
PROBE_DEVICE void reduce(E (&s)[K][BLOCK]) {
    PROBE_SYNC();
    for (unsigned step = BLOCK/2; step; step /= 2) {
        PROBE_LANES(t, step) {
            #pragma unroll
            for (int k = 0; k < K; ++k) s[k][t] = add(s[k][t], s[k][t+step]);
        }
        PROBE_SYNC();
    }
}

template<int K, class Body>
PROBE_DEVICE void round_sum(Body eval, F pairs, E* output, volatile E* partial,
                             unsigned* counter, unsigned blocks) {
    PROBE_SHARED E s[K][BLOCK];
    PROBE_SHARED bool last;
    PROBE_BLOCKS(b, blocks) {
        PROBE_LANES(t, BLOCK) {
            E acc[K]{};
            for (F j = F(b)*BLOCK + t; j < pairs; j += F(blocks)*BLOCK)
                eval(j, acc);
            #pragma unroll
            for (int k = 0; k < K; ++k) s[k][t] = acc[k];
        }
        reduce(s);
        PROBE_LANES(t, 1u) {
            if (blocks == 1) {
                for (int k = 0; k < K; ++k) output[k] = s[k][0];
            } else {
                for (int k = 0; k < K; ++k) {
                    partial[b*K+k].a = s[k][0].a;
                    partial[b*K+k].b = s[k][0].b;
                }
#if defined(__CUDACC__) || defined(__CUDACC_RTC__)
                __threadfence();
                last = atomicAdd(counter, 1u) == blocks-1;
#else
                last = ++*counter == blocks;
#endif
            }
        }
        PROBE_SYNC();
        if (blocks > 1 && last) {
            PROBE_LANES(t, BLOCK) {
                for (int k = 0; k < K; ++k) {
                    E sum{};
                    for (unsigned j = t; j < blocks; j += BLOCK) {
                        volatile E& v = partial[j*K+k];
                        sum = add(sum, E{v.a,v.b});
                    }
                    s[k][t] = sum;
                }
            }
            reduce(s);
            PROBE_LANES(t, 1u) {
                for (int k = 0; k < K; ++k) output[k] = s[k][0];
            }
        }
    }
}
} // namespace probe
#endif
