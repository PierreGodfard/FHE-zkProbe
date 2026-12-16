#ifndef ZKPROBE_LWE_BOOT_CUH
#define ZKPROBE_LWE_BOOT_CUH
#include "round_reduce.cuh"

namespace goldilocks {
// Benchmark keygen. Replace the last column with <mask,z> + e + gadget.
// One block per row. The signed phase vector (-s_i z, s_i) is implicit.
PROBE_KERNEL lwe_body(F* matrix, const signed char* z, const long long* errors,
                    const F* gadget, F bit, F w, F levels) {
    PROBE_SHARED F sums[BLOCK];
    PROBE_BLOCKS(r, w*levels) {
        F* row = matrix + r*w;
        PROBE_LANES(t, BLOCK) {
            F v = 0;
            for (F k = t; k < w-1; k += BLOCK)
                if (z[k]) v = add(v, row[k]);
            sums[t] = v;
        }
        reduce_block(sums);
        PROBE_LANES(t, 1u) {
            F body = add(sums[0], F(errors[r]) + (errors[r] < 0 ? P : 0));
            F k = r / levels, g = bit * gadget[r % levels];
            row[w-1] = k == w-1 ? add(body, g) : (z[k] ? sub(body, g) : body);
        }
        PROBE_SYNC();
    }
}

// GEMM uses level-major order and a padded width d. Zero padding in both
// operands is initialized once by the caller. Pack limbs side by side.
PROBE_KERNEL lwe_pack(const F* matrix, double* packed, F w, F d, F levels,
                    F limbs, F bits) {
    PROBE_FOR(i, levels*w*w) {
        F r = i/w, k = i%w, out = ((r%levels)*d + r/levels)*limbs*d + k;
        F v = matrix[i];
        for (F l = 0; l < limbs; ++l, v >>= bits)
            packed[out + l*d] = double(v & ((F(1)<<bits)-1));
    }
}

PROBE_KERNEL lwe_digits(const F* acc, const long long* shifts, double* digits,
                      F count, F T, F w, F d, F levels, F bits) {
    PROBE_FOR(i, count*T*w) {
        F row = i/w, batch = row/T, k = i%w;
        F j = (row%T - shifts[batch]) & (2*T-1);
        F v = acc[(batch*T + j%T)*w + k];
        F diff = sub(j >= T ? neg(v) : v, acc[i]);
        long long x = static_cast<long long>(diff > P/2 ? diff-P : diff);
        F base = F(1)<<bits;
        double* out = digits + row*levels*d + k;
        for (F l = 0; l+1 < levels; ++l) {
            F low = F(x) & (base-1);
            bool carry = low >= base/2;
            out[l*d] = double(low) - (carry ? double(base) : 0.);
            x = (x >> bits) + carry;
        }
        out[(levels-1)*d] = double(x);
    }
}

PROBE_KERNEL lwe_update(F* acc, const double* sums, F size, F w, F d, F limbs, F bits) {
    PROBE_FOR(i, size) {
        const double* row = sums + (i/w)*limbs*d + i%w;
        F v = 0;
        for (F l = limbs; l > 0; --l) {
            long long x = static_cast<long long>(row[(l-1)*d]);
            v = add(mul(v, F(1)<<bits), F(x) + (x < 0 ? P : 0));
        }
        acc[i] = add(acc[i], v);
    }
}
}
#endif
