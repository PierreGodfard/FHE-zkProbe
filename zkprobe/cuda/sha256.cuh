#ifndef ZKPROBE_CUDA_SHA256_CUH
#define ZKPROBE_CUDA_SHA256_CUH

#if defined(__CUDACC__) || defined(__CUDACC_RTC__)
#define ZKP_SHA_INLINE __device__ __forceinline__
#define ZKP_SHA_KERNEL extern "C" __global__ void
#define ZKP_SHA_FOR(i, n) for (U64 i = U64(blockIdx.x) * blockDim.x + threadIdx.x; \
                              i < (n); i += U64(gridDim.x) * blockDim.x)
#define ZKP_SHA_CONSTANT __device__ __constant__
#else
#define ZKP_SHA_INLINE inline
#define ZKP_SHA_KERNEL inline void
#define ZKP_SHA_FOR(i, n) for (U64 i = 0; i < (n); ++i)
#define ZKP_SHA_CONSTANT constexpr
#endif

namespace zkprobe_sha256 {

using Byte = unsigned char;
using U32 = unsigned int;
using U64 = unsigned long long;
static_assert(sizeof(U32) == 4 && sizeof(U64) == 8, "expected 32- and 64-bit words");

// SHA-256 round constants from FIPS 180-4, section 4.2.2.
ZKP_SHA_CONSTANT U32 K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u,
    0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u,
    0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
    0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu,
    0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au,
    0x5b9cca4fu, 0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

ZKP_SHA_INLINE U32 rotr(U32 x, unsigned bits) {
    return (x >> bits) | (x << (32 - bits));
}
ZKP_SHA_INLINE U32 sigma0(U32 x) { return rotr(x, 7) ^ rotr(x, 18) ^ (x >> 3); }
ZKP_SHA_INLINE U32 sigma1(U32 x) { return rotr(x, 17) ^ rotr(x, 19) ^ (x >> 10); }

// The compressor uses a rolling schedule and overwrites the supplied block.
ZKP_SHA_INLINE void compress(U32* state, U32* schedule) {
    U32 a = state[0], b = state[1], c = state[2], d = state[3];
    U32 e = state[4], f = state[5], g = state[6], h = state[7];
    for (unsigned i = 0; i < 64; ++i) {
        unsigned pos = i & 15;
        if (i >= 16) {
            schedule[pos] += sigma1(schedule[(i - 2) & 15])
                           + schedule[(i - 7) & 15]
                           + sigma0(schedule[(i - 15) & 15]);
        }
        U32 choose = (e & f) ^ (~e & g);
        U32 majority = (a & b) ^ (a & c) ^ (b & c);
        U32 t1 = h + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25))
                   + choose + K[i] + schedule[pos];
        U32 t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + majority;
        h = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
    }
    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

struct Sha256 {
    U32 state[8];
    U32 block[16];
    U64 length;
    unsigned used;

    ZKP_SHA_INLINE Sha256()
        : state{0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u},
          length(0), used(0) {}

    ZKP_SHA_INLINE void push(Byte x) {
        U32& word = block[used >> 2];
        // Assemble big-endian SHA words, overwriting stale schedule data.
        if ((used & 3) == 0) word = x;
        else word = (word << 8) | x;
        ++length;
        if (++used == 64) {
            compress(state, block);
            used = 0;
        }
    }

    ZKP_SHA_INLINE void update(const Byte* data, U64 size) {
        for (U64 i = 0; i < size; ++i) push(data[i]);
    }

    ZKP_SHA_INLINE void update_le64(U64 word) {
        for (unsigned i = 0; i < 8; ++i) {
            push(Byte(word));
            word >>= 8;
        }
    }

    ZKP_SHA_INLINE void finish(Byte* digest) {
        U64 bits = length * 8;
        push(0x80);
        while (used != 56) push(0);
        for (int shift = 56; shift >= 0; shift -= 8) push(Byte(bits >> shift));
        for (unsigned i = 0; i < 8; ++i) {
            U32 x = state[i];
            for (unsigned j = 0; j < 4; ++j) digest[4 * i + j] = Byte(x >> (24 - 8 * j));
        }
    }
};

ZKP_SHA_INLINE void sha256(const Byte* data, U64 size, Byte* digest) {
    Sha256 hash;
    hash.update(data, size);
    hash.finish(digest);
}

ZKP_SHA_INLINE U32 reverse_bytes(U32 x) {
    return (x << 24) | ((x & 0x0000ff00u) << 8)
         | ((x & 0x00ff0000u) >> 8) | (x >> 24);
}

ZKP_SHA_INLINE void hash_column(const U64* column, U64 rows, U64 stride, Byte* digest) {
    Sha256 hash;
    U32 carry = 0x00;  // Leaf prefix, followed by the last byte of each field word.
    U64 row = 0;
    for (; rows - row >= 8; row += 8) {
        // Each block starts with the carry byte and includes seven bytes of
        // its last field word. Load eight complete field words as uint64s.
        for (unsigned j = 0; j < 8; ++j) {
            U64 word = column[(row + j) * stride];
            U32 lo = reverse_bytes(U32(word));
            U32 hi = reverse_bytes(U32(word >> 32));
            hash.block[2 * j] = (carry << 24) | (lo >> 8);
            hash.block[2 * j + 1] = (lo << 24) | (hi >> 8);
            carry = Byte(hi);
        }
        compress(hash.state, hash.block);
    }
    hash.push(Byte(carry));
    hash.length += row * 8;
    for (; row < rows; ++row) hash.update_le64(column[row * stride]);
    hash.finish(digest);
}

ZKP_SHA_KERNEL zk_pcs_hash_columns(const U64* matrix, Byte* leaves, U64 rows, U64 cols) {
    ZKP_SHA_FOR(col, cols) {
        hash_column(rows ? matrix + col : matrix, rows, cols, leaves + 32 * col);
    }
}

ZKP_SHA_KERNEL zk_pcs_merkle_level(const Byte* children, Byte* parents, U64 pairs) {
    ZKP_SHA_FOR(i, pairs) {
        Sha256 hash;
        hash.push(0x01);
        hash.update(children + 64 * i, 64);
        hash.finish(parents + 32 * i);
    }
}

}  // namespace zkprobe_sha256

#undef ZKP_SHA_INLINE
#undef ZKP_SHA_KERNEL
#undef ZKP_SHA_FOR
#undef ZKP_SHA_CONSTANT
#endif  // ZKPROBE_CUDA_SHA256_CUH
