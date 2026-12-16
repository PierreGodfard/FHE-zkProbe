#include "round_reduce.cuh"
#include "sha256.cuh"

namespace probe {
PROBE_KERNEL fri_prepare(const F* input, F* work, F k, F blowup) {
    // Bit-reversed zero padding followed by log_blowup stages simply
    // replicates each input coefficient. Never materialize the zeros.
    PROBE_FOR(j, (F(1)<<k)*blowup) {
#if defined(__CUDACC__) || defined(__CUDACC_RTC__)
        F i = k ? __brevll(j / blowup) >> (64-k) : 0;
#else
        F i = reverse_bits(j / blowup, k);
#endif
        work[j] = input[i];
    }
}

// Low and high digits of the twiddle exponent, at most 1 MiB combined.
PROBE_KERNEL fri_powers(F* powers, F root, F high, F radix, F count) {
    PROBE_FOR(i, count) {
        F x = i < radix ? root : high, y = 1;
        for (F j = i < radix ? i : i-radix; j; j >>= 1) {
            if (j & 1) y = mul(y, x);
            x = mul(x, x);
        }
        powers[i] = y;
    }
}

PROBE_DEVICE void butterfly(F& a, F& b, F w) {
    F v = mul(b, w);
    b = sub(a, v);
    a = add(a, v);
}

// Register-local group of one, two or three successive radix-2 stages.
// 'span' is the lower stage's half-width. w is the LAST stage's twiddle.
template<int R>
PROBE_DEVICE void stages(F* work, const F* powers, F radix, F n, F span) {
    constexpr F I = 281474976710656ULL;          // primitive fourth root
    constexpr F Z = 18446744069397807105ULL;    // primitive eighth root
    PROBE_FOR(i, n/R) {
        F j = i & (span-1), first = (i-j)*R + j;
        F e = j * (n/(R*span));
        F w = mul(powers[e & (radix-1)], powers[radix + e/radix]);
        F a[R];
        #pragma unroll
        for (int t = 0; t < R; ++t) a[t] = work[first + t*span];
        if (R >= 4) {
            F w2 = mul(w,w), first_twiddle = R == 8 ? mul(w2,w2) : w2;
            #pragma unroll
            for (int t = 0; t < R; t += 2) butterfly(a[t], a[t+1], first_twiddle);
            if (R == 8) {
                #pragma unroll
                for (int t = 0; t < R; t += 4) {
                    butterfly(a[t], a[t+2], w2);
                    butterfly(a[t+1], a[t+3], mul(w2,I));
                }
            }
        }
        butterfly(a[0], a[R/2], w);
        if (R >= 4) butterfly(a[1], a[R/2+1], mul(w,R == 4 ? I : Z));
        if (R == 8) {
            butterfly(a[2], a[6], mul(w,I));
            butterfly(a[3], a[7], mul(mul(w,I),Z));
        }
        #pragma unroll
        for (int t = 0; t < R; ++t) work[first + t*span] = a[t];
    }
}
PROBE_KERNEL fri_ntt(F* work, const F* powers, F radix, F n, F span, F r) {
    if (r == 8) stages<8>(work,powers,radix,n,span);
    else if (r == 4) stages<4>(work,powers,radix,n,span);
    else stages<2>(work,powers,radix,n,span);
}

// Fast path for whole groups of eight words, including every internal
// node. The prefix displaces one byte into the final padding block.
PROBE_KERNEL fri_hash(const F* data, unsigned char* dest, F rows, F count, F parent) {
    using namespace zkprobe_sha256;
    PROBE_FOR(i, count) {
        Sha256 hash;
        U32 carry = U32(parent);
        for (F row = 0; row < rows; row += 8) {
            #pragma unroll
            for (unsigned j = 0; j < 8; ++j) {
                F word = data[parent ? 8*i+j : (row+j)*count+i];
                U32 a = reverse_bytes(U32(word)), b = reverse_bytes(U32(word>>32));
                hash.block[2*j] = (carry<<24) | (a>>8);
                hash.block[2*j+1] = (a<<24) | (b>>8);
                carry = Byte(b);
            }
            compress(hash.state, hash.block);
        }
        hash.block[0] = (carry<<24) | 0x800000;
        #pragma unroll
        for (int j = 1; j < 14; ++j) hash.block[j] = 0;
        hash.block[14] = U32(rows>>26);
        hash.block[15] = U32(rows*64+8);
        compress(hash.state, hash.block);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            U32 x = hash.state[j];
            for (int t = 0; t < 4; ++t) dest[32*i+4*j+t] = Byte(x>>(24-8*t));
        }
    }
}

struct Coset {
    E r[5];
    F inv[32]; // w_N^(-2^i)
    F z[16];   // w_N^(-m*i)
};
PROBE_DEVICE E lift(F v) { return {v,0}; }
PROBE_DEVICE E lift(E v) { return v; }
template<class T>
PROBE_DEVICE void cosets(const T* code, E* out, F m, F s, const Coset& p) {
    PROBE_FOR(j, m) {
        F x = 1;
        for (F i = 0, e = j; e; e >>= 1, ++i)
            if (e&1) x = mul(x,p.inv[i]);
        E a[16];
        for (F l = 0; l < s; ++l) {
            F h = F(1) << (s-l-1);
            for (F t = 0; t < h; ++t) {
                E u = l ? a[t] : lift(code[j+t*m]);
                E v = l ? a[t+h] : lift(code[j+(t+h)*m]);
                E odd = mul(sub(u,v), mul(x,p.z[t<<l]));
                a[t] = mul(fold(add(u,v),odd,p.r[l]), (P+1)/2);
            }
            x = mul(x,x);
        }
        out[j] = a[0];
    }
}
PROBE_KERNEL fri_cosets(const F* code, E* out, F m, F s, F ext, Coset p) {
    if (ext) cosets(reinterpret_cast<const E*>(code),out,m,s,p);
    else cosets(code,out,m,s,p);
}

template<class T>
struct Dot {
    const T* f;
    const E* g;
    PROBE_DEVICE void operator()(F j, E* acc) const {
        Round h = products(f[2*j], f[2*j+1], g[2*j], g[2*j+1]);
        acc[0] = add(acc[0],h.h0);
        acc[1] = add(acc[1],h.h1);
        acc[2] = add(acc[2],h.h2);
    }
};
PROBE_KERNEL fri_round(const F* f, const E* g, F ext, F m, E* out,
                       E* partial, unsigned* counter, F blocks) {
    if (ext) round_sum<3>(Dot<E>{reinterpret_cast<const E*>(f),g},m,out,partial,counter,blocks);
    else round_sum<3>(Dot<F>{f,g},m,out,partial,counter,blocks);
}
PROBE_KERNEL fri_tables(const F* f, const E* g, E* a, E* b, F m, F ext, E r) {
    PROBE_FOR(j,m) {
        const E* fe = reinterpret_cast<const E*>(f);
        a[j] = ext ? fold(fe[2*j],fe[2*j+1],r) : fold(f[2*j],f[2*j+1],r);
        if (g) b[j] = fold(g[2*j],g[2*j+1],r);
    }
}
} // namespace probe
