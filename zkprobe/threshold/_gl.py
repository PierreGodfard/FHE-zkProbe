"""Self-contained Goldilocks helpers (numpy uint64, canonical representatives in [0, p)).

p = 2^64 - 2^32 + 1.  7 generates the multiplicative group, so
psi = 7^((p-1)/(2N)) is a primitive 2N-th root of unity for every power of two 2N <= 2^32.

Provided: add/sub/neg/mul (vectorised, mul via 32-bit limbs), modular sums, signed
embeddings, and a negacyclic NTT over Z_p[X]/(X^N + 1) acting on the last axis.
The forward transform returns values in bit-reversed order; this is irrelevant for
pointwise products and the inverse transform expects the same order.
"""
import numpy as np

P = (1 << 64) - (1 << 32) + 1
HALF_P = (P - 1) // 2
_P = np.uint64(P)
_EPS = np.uint64((1 << 32) - 1)          # 2^64 mod p
_M32 = np.uint64(0xFFFFFFFF)
_S32 = np.uint64(32)
_HALF = np.uint64(HALF_P)
GENERATOR = 7


def add(a, b):
    """(a + b) mod p for canonical inputs."""
    s = a + b
    s = s + _EPS * (s < a).astype(np.uint64)      # wrapped past 2^64: add 2^64 mod p
    return s - _P * (s >= _P).astype(np.uint64)


def sub(a, b):
    """(a - b) mod p for canonical inputs."""
    d = a - b
    return d + _P * (a < b).astype(np.uint64)     # wrapping add of p


def neg(a):
    return (_P - a) * (a != 0).astype(np.uint64)


def mul(a, b):
    """(a * b) mod p; 64x64 -> 128 bit product through 32-bit limbs, then Goldilocks reduction."""
    a = np.asarray(a, dtype=np.uint64)
    b = np.asarray(b, dtype=np.uint64)
    al = a & _M32
    ah = a >> _S32
    bl = b & _M32
    bh = b >> _S32
    ll = al * bl
    lh = al * bh
    hl = ah * bl
    hh = ah * bh
    t = (ll >> _S32) + (lh & _M32) + (hl & _M32)
    lo = (ll & _M32) | ((t & _M32) << _S32)
    hi = hh + (lh >> _S32) + (hl >> _S32) + (t >> _S32)
    # x = lo + hi_lo * 2^64 + hi_hi * 2^96,  2^64 = 2^32 - 1,  2^96 = -1  (mod p)
    hi_hi = hi >> _S32
    hi_lo = hi & _M32
    t0 = lo - hi_hi
    t0 = t0 - _EPS * (lo < hi_hi).astype(np.uint64)
    t1 = hi_lo * _EPS
    r = t0 + t1
    r = r + _EPS * (r < t1).astype(np.uint64)
    return r - _P * (r >= _P).astype(np.uint64)


def reduce64(x):
    """Canonicalise arbitrary uint64 values (< 2^64 < 2p)."""
    x = np.asarray(x, dtype=np.uint64)
    return x - _P * (x >= _P).astype(np.uint64)


def from_signed(x):
    """Embed signed int64 values (|x| < 2^63) as x mod p."""
    x = np.asarray(x, dtype=np.int64)
    return x.astype(np.uint64) + _P * (x < 0).astype(np.uint64)


def to_signed(x):
    """Centred representative in (-p/2, p/2] as int64 (always fits)."""
    x = np.asarray(x, dtype=np.uint64)
    return (x - _P * (x > _HALF).astype(np.uint64)).astype(np.int64)


def sum_mod(x, axis=None):
    """Modular sum of canonical elements along an axis (up to 2^31 terms)."""
    x = np.asarray(x, dtype=np.uint64)
    lo = np.asarray((x & _M32).sum(axis=axis, dtype=np.uint64))
    hi = np.asarray((x >> _S32).sum(axis=axis, dtype=np.uint64))
    shape = lo.shape
    lo, hi = lo.reshape(-1), hi.reshape(-1)       # arrays: no scalar-overflow warnings
    r = add(reduce64(lo), mul(reduce64(hi), np.uint64(1 << 32))).reshape(shape)
    return r[()] if shape == () else r


def signed_combo(lo_sum, hi_sum):
    """Reduce lo_sum + 2^32 * hi_sum mod p where both are exact signed int64 sums."""
    return add(from_signed(lo_sum), mul(from_signed(hi_sum), np.uint64(1 << 32)))


def uniform(rng, shape):
    """Uniform field elements."""
    return rng.integers(0, P, size=shape, dtype=np.uint64)


def inv(x):
    return pow(int(x), P - 2, P)


class NegacyclicNTT:
    """Negacyclic NTT of size N (power of two) over Z_p[X]/(X^N + 1), last axis."""

    _cache = {}

    def __new__(cls, N):
        if N in cls._cache:
            return cls._cache[N]
        self = super().__new__(cls)
        assert N >= 2 and N & (N - 1) == 0
        self.N = N
        psi = pow(GENERATOR, (P - 1) // (2 * N), P)       # primitive 2N-th root
        assert pow(psi, N, P) == P - 1
        self.psi = psi
        omega = psi * psi % P
        psi_inv, omega_inv, n_inv = inv(psi), inv(omega), inv(N)

        def powers(g, count, scale=1):
            out, cur = [], scale
            for _ in range(count):
                out.append(cur)
                cur = cur * g % P
            return np.array(out, dtype=np.uint64)

        self.twist = powers(psi, N)
        self.untwist = powers(psi_inv, N, n_inv)           # psi^-i / N
        self.w, self.w_inv = {}, {}
        ln = N // 2
        while ln >= 1:
            step = N // (2 * ln)
            self.w[ln] = powers(pow(omega, step, P), ln)
            self.w_inv[ln] = powers(pow(omega_inv, step, P), ln)
            ln //= 2
        cls._cache[N] = self
        return self

    def fwd(self, x):
        N = self.N
        lead = x.shape[:-1]
        x = mul(x, self.twist)
        ln = N // 2
        while ln >= 1:
            x = x.reshape(lead + (N // (2 * ln), 2, ln))
            u = x[..., 0, :]
            v = x[..., 1, :]
            x = np.stack([add(u, v), mul(sub(u, v), self.w[ln])], axis=-2)
            ln //= 2
        return x.reshape(lead + (N,))

    def inv(self, x):
        N = self.N
        lead = x.shape[:-1]
        ln = 1
        while ln <= N // 2:
            x = x.reshape(lead + (N // (2 * ln), 2, ln))
            u = x[..., 0, :]
            v = mul(x[..., 1, :], self.w_inv[ln])
            x = np.stack([add(u, v), sub(u, v)], axis=-2)
            ln *= 2
        return mul(x.reshape(lead + (N,)), self.untwist)


def negacyclic_rotate(x, k):
    """Multiply polynomial(s) (last axis) by X^k in Z_p[X]/(X^N + 1), any integer k."""
    N = x.shape[-1]
    k %= 2 * N
    if k >= N:
        x = neg(x)
        k -= N
    if k == 0:
        return x
    return np.concatenate([neg(x[..., N - k:]), x[..., :N - k]], axis=-1)
