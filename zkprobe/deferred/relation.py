"""The public linear relation that a deferred-comparison ciphertext satisfies.

This file is the INTERFACE between the encryption side (keys.py, protocol.py)
and Bob's zero-knowledge proof (proof.py).  The proof only uses the three dense
matrices, sparse_rows() and the lengths; the meaning of the columns is
documented here for the reader.

Output vector  out in F_p^K,  K = n + 1 + C  (C = 128):
    columns 0 .. n-1          the mask vector a_out
    column  n                 slot 0 (the masked score)
    columns n + 1 + k, k < C  authentication slot k = 4 t + c  (wire t < 32, chunk c < 4)

Witness: x in Z^d (signed 8-bit activations, as field elements) and the TAIL,
all of whose entries must be bits, in this order:
    u    (m)          binary re-randomiser
    R    (32)         bits of the score mask r = sum 2^t R_t
    Rlow (32)         bits of the low-order pad of slot 0
    then for every k < C:   mu[k] (30 bits)   pad of the authentication payload
                            nu[k] (32 bits)   low-order pad of slot k

Relation (mod p):
    out = M_x^T x + M_u^T u + M_R^T R + sum_s coeffs[s] * bit_s * e_{cols[s]}
with
    M_x (d, K)   row i = (A_i   | b_i[0..C])
    M_u (m, K)   row j = (A'_j  | b'_j[0..C])
    M_R (32, K)  row t = (A''_t | b''_t[0..C])  with DELTA * 2^t ADDED in column n
    sparse rows, in tail order:
        Rlow_t   -> (column n,         2^t)                 t < 32
        mu[k][i] -> (column n + 1 + k, 4 * DELTA * 2^i)     i < 30
        nu[k][i] -> (column n + 1 + k, 2^i)                 i < 32
    (so sparse_rows() has length 32 + 62 * C).

Written out, with r = sum 2^t R_t, rlow = sum 2^t Rlow_t, mu_k, nu_k likewise:
    a_out    = x^T A + u^T A' + R^T A''
    out[n]   = x^T b[:,0] + u^T b'[:,0] + R^T b''[:,0] + DELTA * r + rlow
    out[n+1+k] = x^T b[:,k] + u^T b'[:,k] + R^T b''[:,k] + 4 * DELTA * mu_k + nu_k

What the proof must NOT forget (it is not visible in this file): the range of
x (signed 8-bit) is needed for Alice's decryption to be exact; it is the job of
the proof of inference that discharges the evaluation claim on x.
"""
import numpy as np

from ..field import P, add, mul, fsum, from_int
from .keys import WIRES, CHUNK_BITS, C, SLOTS, DELTA, AUTH_GUARD, U64

MU_BITS = CHUNK_BITS      # 30
NU_BITS = 32
SPARSE_PER_SLOT = MU_BITS + NU_BITS   # 62


class Relation:
    """out = M_x^T x + M_u^T u + M_R^T R + sparse bit terms (mod p)."""

    def __init__(self, M_x, M_u, M_R, n):
        self.M_x = np.ascontiguousarray(M_x, dtype=U64)
        self.M_u = np.ascontiguousarray(M_u, dtype=U64)
        self.M_R = np.ascontiguousarray(M_R, dtype=U64)
        self.d = int(self.M_x.shape[0])
        self.m = int(self.M_u.shape[0])
        self.n = int(n)
        self.C = C
        self.K = self.n + 1 + C
        for M in (self.M_x, self.M_u, self.M_R):
            if M.ndim != 2 or M.shape[1] != self.K:
                raise ValueError("relation matrices must have K = n + 1 + C columns")
        if self.M_R.shape[0] != WIRES:
            raise ValueError("M_R must have 32 rows")
        self._sparse = None

    # ---- sparse bit rows
    def sparse_rows(self):
        """(cols int64[32 + 62 C], coeffs uint64[32 + 62 C]) in tail order:
        Rlow (32), then for each k: mu[k] (30), nu[k] (32)."""
        if self._sparse is None:
            n = self.n
            cols = [np.full(WIRES, n, dtype=np.int64)]
            coeffs = [np.array([1 << t for t in range(WIRES)], dtype=U64)]
            mu_c = np.array([(AUTH_GUARD * DELTA * (1 << i)) % P for i in range(MU_BITS)], dtype=U64)
            nu_c = np.array([1 << i for i in range(NU_BITS)], dtype=U64)
            per_slot = np.concatenate([mu_c, nu_c])
            for k in range(C):
                cols.append(np.full(SPARSE_PER_SLOT, n + 1 + k, dtype=np.int64))
                coeffs.append(per_slot)
            self._sparse = (np.concatenate(cols), np.concatenate(coeffs))
        return self._sparse

    @property
    def tail_len(self):
        return self.m + WIRES + WIRES + SPARSE_PER_SLOT * C

    # ---- witness packing
    @staticmethod
    def sparse_bits(Rlow, mu, nu):
        """The sparse witness bits in the order of sparse_rows(): uint64[32 + 62 C]."""
        Rlow = np.asarray(Rlow).reshape(WIRES)
        mu = np.asarray(mu).reshape(C, MU_BITS)
        nu = np.asarray(nu).reshape(C, NU_BITS)
        return np.concatenate([Rlow, np.concatenate([mu, nu], axis=1).reshape(-1)]).astype(U64)

    def tail(self, u, R, Rlow, mu, nu):
        """The whole tail (u | R | Rlow | per k: mu, nu) as uint64[tail_len]."""
        u = np.asarray(u).reshape(self.m).astype(U64)
        R = np.asarray(R).reshape(WIRES).astype(U64)
        return np.concatenate([u, R, self.sparse_bits(Rlow, mu, nu)])

    # ---- reference evaluation (plain field arithmetic, no shortcuts)
    def apply(self, x, u, R, Rlow, mu, nu):
        """out (K,) uint64 = M_x^T x + M_u^T u + M_R^T R + sparse terms (mod p).
        x: signed integers or field elements (d,); the rest: bits."""
        x = np.asarray(x)
        xf = x if x.dtype == U64 else from_int(x.astype(np.int64))
        if xf.shape != (self.d,):
            raise ValueError("x must have length d")
        out = np.zeros(self.K, dtype=U64)
        for M, v in ((self.M_x, xf), (self.M_u, np.asarray(u).reshape(self.m).astype(U64)),
                     (self.M_R, np.asarray(R).reshape(WIRES).astype(U64))):
            for s in range(0, M.shape[0], 256):
                out = add(out, fsum(mul(M[s:s + 256], v[s:s + 256, None]), axis=0))
        cols, coeffs = self.sparse_rows()
        bits = self.sparse_bits(Rlow, mu, nu)
        terms = mul(coeffs, bits)
        # Rlow -> column n
        out[self.n] = add(out[self.n], fsum(terms[:WIRES]))
        per = fsum(terms[WIRES:].reshape(C, SPARSE_PER_SLOT), axis=1)
        out[self.n + 1:] = add(out[self.n + 1:], per)
        return out

    def check_witness(self, out, x, u, R, Rlow, mu, nu, x_bound=128):
        """Plain (NOT zero-knowledge) check of the statement the proof shows:
        every tail entry is a bit, x is in range and the relation holds.
        Used by the tests as a stand-in for proof.py."""
        for v in (u, R, Rlow, mu, nu):
            v = np.asarray(v)
            if bool(((v != 0) & (v != 1)).any()):
                return False
        x = np.asarray(x).astype(np.int64)
        if int(x.min(initial=0)) < -x_bound or int(x.max(initial=0)) >= x_bound:
            return False
        return bool((self.apply(x, u, R, Rlow, mu, nu) == np.asarray(out, dtype=U64)).all())


def build_relation(public_key):
    """Relation of a PublicKey (keys.py).  Both parties build it themselves
    from the seed and the published bodies.  Bob must pass the copy made by
    keys.receive_public_key (``Bob(pk).pk``): it is rebuilt from plain types
    and its mask vectors are expanded from the seed, not taken from a cache
    that came with the key."""
    pk = public_key
    d, m, n = pk.d, pk.m, pk.n
    A = pk.masks()
    B = np.asarray(pk.bodies)
    if A.shape != (d + m + WIRES, n) or B.shape != (d + m + WIRES, SLOTS):
        raise ValueError("public key has inconsistent shapes")
    M = np.concatenate([A, B], axis=1)
    M_R = M[d + m:].copy()
    M_R[:, n] = add(M_R[:, n], np.array([(DELTA << t) % P for t in range(WIRES)], dtype=U64))
    return Relation(M[:d], M[d:d + m], M_R, n)
