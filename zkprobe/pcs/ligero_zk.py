"""Zero-knowledge variant of the Ligero-style PCS in ligero.py (OPTIONAL, less
tested than ligero.py; same transcript interface and index conventions).

Changes with respect to ligero.py (standard Ligero masking):
  * every row gets t uniformly random extra coefficients (positions K..K+t-1,
    K = 2^m2) before Reed-Solomon encoding; the codeword length is the least
    power of two N >= blowup * (K + t), so the rate stays <= 1/blowup.  Any t
    opened positions of a row are then jointly uniform (Vandermonde argument;
    the evaluation points are nonzero).
  * four extra uniformly random base-field rows are committed: (z0, z1) form
    an E-row z = z0 + z1*X masking the evaluation row, (y0, y1) mask the
    proximity row.
  * each column hash is salted with 32 random bytes (revealed when opened).
Opening at r:  prover sends s = <z[:K], eq(r_lo)> and the value; the
verifier's challenge alpha gives u* = z + alpha * eq(r_hi)^T M~ (M~ = padded
data rows) and u_prox = y + rho^T M~.  Checks: <u*[:K], eq(r_lo)> = s +
alpha*value; at each opened column j, enc(u*)[j] = col[R] + X col[R+1] +
alpha * eq(r_hi)^T col[:R] and enc(u_prox)[j] = col[R+2] + X col[R+3] +
rho^T col[:R].
What the verifier sees is simulatable from the value alone (honest-verifier ZK
in the random-oracle model) FOR ONE OPENING per commitment: the mask rows are
one-time.  Opening the same commitment at a second point reuses z, y and the
pads and is NOT zero-knowledge; batch claims into one point first.
The claimed value itself is of course revealed.  Randomness is os.urandom.
Soundness: same column-sampling estimate as ligero.py (rate <= 1/4; the sampling
exponent is stated separately there and is not a complete bound), plus 1/|E|
for alpha, plus the field and composition terms listed in ligero.py ("What the
query exponents do NOT include"), with the same qualifications on the
attack's asymptotic tightness and on Fiat-Shamir.  The evaluation and proximity combinations
here carry DIFFERENT mask rows (z and y), so the masked proximity test needs its
own joint-decoding argument over data rows plus mask rows; that argument is
assumed to follow the plain one and is not proven.
Simulation sketch: any t distinct queried nonzero points give an invertible
(scaled Vandermonde) map on the t random tail coefficients of a row, so the
opened data columns are uniform; s is the image of a random mask row, u* is
uniform subject to the checked inner product, u_prox is uniform; the mask-row
columns are then determined.  Repeated queries reuse the same column.  The
salted leaves and the simulated root need the random-oracle argument.
Public verification (verify) uses the scheme defaults (241 queries, blow-up 4)
as minimums unless the caller states other ones.
"""
import hashlib
import os
from dataclasses import dataclass

import numpy as np

from . import _gl as g
from ..canon import canon_all
from ..errors import VerificationError, vcanon
from .ligero import (PCSParams, _merkle_layers, _merkle_path, _draw_rho, _draw_indices,
                     check_paths, _u64_array)

U64 = np.uint64
N_MASK = 4


def _rand_field(shape):
    n = int(np.prod(shape))
    a = np.frombuffer(os.urandom(8 * n), dtype="<u8").astype(U64)
    bad = a >= U64(g.P)
    while bad.any():
        a[bad] = np.frombuffer(os.urandom(8 * int(bad.sum())), dtype="<u8")
        bad = a >= U64(g.P)
    return a.reshape(shape)


def _encode(rows, N):
    padded = np.zeros(rows.shape[:-1] + (N,), dtype=U64)
    padded[..., :rows.shape[-1]] = rows
    return g.ntt(padded)


def _encode_ext(rows, N):
    return np.stack([_encode(rows[..., 0], N), _encode(rows[..., 1], N)], axis=-1)


def _leaf(col, salt):
    return hashlib.sha256(b"\x02" + np.ascontiguousarray(col, dtype="<u8").tobytes() + salt).digest()


@dataclass(frozen=True)
class ZKCommitment:
    root: bytes
    m: int
    m1: int
    m2: int
    blowup: int
    queries: int

    @property
    def row_len(self):
        return (1 << self.m2) + self.queries

    @property
    def n_cols(self):
        need = self.blowup * self.row_len
        return 1 << (need - 1).bit_length()

    def to_bytes(self):
        return b"zk" + self.root + bytes([self.m, self.m1, self.m2, self.blowup]) + int(self.queries).to_bytes(4, "little")


@dataclass
class ZKProverState:
    commitment: ZKCommitment
    Mx: np.ndarray        # (R + 4, K + t) padded data rows + mask rows
    enc_t: np.ndarray     # (N, R + 4)
    salts: list
    layers: list
    opened: bool = False


@dataclass
class ZKOpeningProof:
    s: np.ndarray         # (2,)
    u_star: np.ndarray    # (K + t, 2)
    u_prox: np.ndarray    # (K + t, 2)
    columns: np.ndarray   # (t, R + 4)
    salts: list
    paths: list

    def to_bytes(self):
        return (self.s.astype("<u8").tobytes() + self.u_star.astype("<u8").tobytes()
                + self.u_prox.astype("<u8").tobytes() + self.columns.astype("<u8").tobytes()
                + b"".join(self.salts) + b"".join(h for p in self.paths for h in p))

    def size_bytes(self):
        return len(self.to_bytes())


def commit(v, params=None):
    params = params or PCSParams()
    v = np.asarray(v)
    v = g.from_signed(v) if v.dtype != U64 else v
    n = v.shape[0]
    if v.ndim != 1 or n == 0 or n & (n - 1) or not g.is_canonical(v):
        raise ValueError("table must be canonical field elements, length a power of two")
    m = n.bit_length() - 1
    m1 = m // 2 if params.m1 is None else params.m1
    m2 = m - m1
    R, K, t = 1 << m1, 1 << m2, params.queries
    com0 = ZKCommitment(b"", m, m1, m2, params.blowup, t)
    N = com0.n_cols
    Mx = _rand_field((R + N_MASK, K + t))
    Mx[:R, :K] = v.reshape(R, K)
    enc_t = np.ascontiguousarray(_encode(Mx, N).T, dtype="<u8")
    salt_bytes = os.urandom(32 * N)
    salts = [salt_bytes[32 * j:32 * j + 32] for j in range(N)]
    leaves = [hashlib.sha256(b"\x02" + row.tobytes() + s).digest() for row, s in zip(enc_t, salts)]
    layers = _merkle_layers(leaves)
    com = ZKCommitment(layers[-1][0], m, m1, m2, params.blowup, t)
    return com, ZKProverState(com, Mx, enc_t, salts, layers)


def _absorb_claim(transcript, com, r, value, s):
    transcript.absorb(b"pcszk/commitment", com.to_bytes())
    transcript.absorb(b"pcszk/point", np.ascontiguousarray(r, dtype=U64).reshape(-1))
    transcript.absorb(b"pcszk/value", np.ascontiguousarray(value, dtype=U64).reshape(-1))
    transcript.absorb(b"pcszk/s", np.ascontiguousarray(s, dtype=U64).reshape(-1))


def _absorb_rows(transcript, u_star, u_prox):
    transcript.absorb(b"pcszk/u_star", np.ascontiguousarray(u_star, dtype=U64).reshape(-1))
    transcript.absorb(b"pcszk/u_prox", np.ascontiguousarray(u_prox, dtype=U64).reshape(-1))


def open(state, r, transcript, allow_reuse=False):
    com = state.commitment
    if state.opened and not allow_reuse:
        raise RuntimeError("ZK commitment already opened once: a second opening is not zero-knowledge")
    r = np.asarray(r, dtype=U64).reshape(-1, 2)
    if r.shape[0] != com.m:
        raise ValueError("point has wrong number of variables")
    R, K = 1 << com.m1, 1 << com.m2
    eq_lo = g.eq_table(r[:com.m2])
    eq_hi = g.eq_table(r[com.m2:])
    data = state.Mx[:R]
    z = np.stack([state.Mx[R], state.Mx[R + 1]], axis=-1)
    y = np.stack([state.Mx[R + 2], state.Mx[R + 3]], axis=-1)
    u = g.ext_combine_rows(eq_hi, data)                 # secret, never sent
    value = g.edot(u[:K], eq_lo)
    s = g.edot(z[:K], eq_lo)
    _absorb_claim(transcript, com, r, value, s)
    alpha = np.asarray(transcript.challenge_ext(), dtype=U64)
    rho = _draw_rho(transcript, R)
    u_star = g.eadd(z, g.emul(u, alpha))
    u_prox = g.eadd(y, g.ext_combine_rows(rho, data))
    _absorb_rows(transcript, u_star, u_prox)
    idx = _draw_indices(transcript, com.queries, com.n_cols)
    state.opened = True
    return value, ZKOpeningProof(s, u_star, u_prox, np.ascontiguousarray(state.enc_t[idx]).astype(U64),
                                 [state.salts[j] for j in idx], [_merkle_path(state.layers, j) for j in idx])


def pinned_commitment(com, m, params=None, name="commitment"):
    """Verifier side, masked variant of ligero.pinned_commitment: returns a NEW ZKCommitment
    built from the prover's 32-byte root and the verifier's own (m, row split, blow-up,
    queries).  ``com`` is a ZKCommitment object or the bare root; declared fields that
    differ from the verifier's values are rejected (VerificationError)."""
    from . import ligero as _lig
    pp = params if params is not None else PCSParams()
    if type(m) is not int or not 0 <= m <= 2 * _lig.MAX_LOG_SIZE:
        raise VerificationError("%s: bad table size" % name)
    m1 = m // 2 if pp.m1 is None else pp.m1
    for v in (m1, pp.blowup, pp.queries):
        if type(v) is not int:
            raise VerificationError("%s: the verifier's PCS parameters are not plain ints" % name)
    if not _lig.well_formed(ZKCommitment(bytes(32), m, m1, m - m1, pp.blowup, pp.queries), ZKCommitment):
        raise VerificationError("%s: the verifier's PCS parameters are out of range" % name)
    com = vcanon(com, name)
    if type(com) is bytes:
        root = com
    elif type(com) is ZKCommitment:
        root = com.root
        got = (com.m, com.m1, com.m2, com.blowup, com.queries)
        want = (m, m1, m - m1, pp.blowup, pp.queries)
        if any(type(x) is not int for x in got) or got != want:
            raise VerificationError("%s: declares (m, m1, m2, blowup, queries) = %r, the verifier "
                                    "requires %r" % (name, got, want))
    else:
        raise VerificationError("%s: not a masked Ligero commitment" % name)
    if type(root) is not bytes or len(root) != 32:
        raise VerificationError("%s: root is not 32 bytes" % name)
    return ZKCommitment(root, m, m1, m - m1, pp.blowup, pp.queries)


def verify(com, r, value, proof, transcript, min_queries=None, min_blowup=None):
    """Check an opening; everything received is first rebuilt by zkprobe.canon.canon and
    the verifier's parameter policy is enforced (see zkprobe.pcs.ligero.check_params;
    without min_queries / min_blowup: the scheme defaults, 241 and 4)."""
    try:
        from . import ligero as _lig
        com, r, value, proof = canon_all(com, r, value, proof)
        if type(com) is not ZKCommitment or type(proof) is not ZKOpeningProof:
            return False
        if not _lig.check_params(com, min_queries, min_blowup):
            return False
        return _verify(com, r, value, proof, transcript)
    except Exception:
        return False


def check_salted_paths(root, idx, cols, salts, paths, depth):
    """Verifier: salted Merkle check of ``len(idx)`` opened columns by an INDEX loop over
    the verifier's own count.  ``salts`` must be an exact list of exactly that many
    32-byte ``bytes`` values and ``paths`` an exact list of as many paths."""
    n = len(idx)
    if type(salts) is not list or len(salts) != n or cols.shape[0] != n:
        return False
    leaves = []
    for i in range(n):
        salt = salts[i]
        if type(salt) is not bytes or len(salt) != 32:
            return False
        leaves.append(_leaf(cols[i], salt))
    return check_paths(root, idx, leaves, paths, depth)


def _verify(com, r, value, proof, transcript):
    """com, proof: canonical objects (see verify)."""
    R, K, N, L = 1 << com.m1, 1 << com.m2, com.n_cols, com.row_len
    r = np.asarray(r, dtype=U64).reshape(-1, 2)
    n_open = min(com.queries, N)
    if r.shape[0] != com.m or com.m1 + com.m2 != com.m:
        return False
    value = _u64_array(np.asarray(value), (2,))
    s, us, up = _u64_array(proof.s, (2,)), _u64_array(proof.u_star, (L, 2)), _u64_array(proof.u_prox, (L, 2))
    cols = _u64_array(proof.columns, (n_open, R + N_MASK))
    if any(x is None for x in (value, s, us, up, cols)) or not g.is_canonical(r):
        return False
    eq_lo = g.eq_table(r[:com.m2])
    eq_hi = g.eq_table(r[com.m2:])
    _absorb_claim(transcript, com, r, value, s)
    alpha = np.asarray(transcript.challenge_ext(), dtype=U64)
    rho = _draw_rho(transcript, R)
    _absorb_rows(transcript, us, up)
    idx = _draw_indices(transcript, com.queries, N)
    if len(idx) != n_open:
        return False
    if not np.array_equal(g.edot(us[:K], eq_lo), g.eadd(s, g.emul(alpha, value))):
        return False
    depth = N.bit_length() - 1
    if not check_salted_paths(com.root, idx, cols, proof.salts, proof.paths, depth):
        return False
    idx_a = np.asarray(idx, dtype=np.int64)
    enc_s = _encode_ext(us, N)[idx_a]
    enc_p = _encode_ext(up, N)[idx_a]
    data = cols[:, :R]
    comb_eq = np.stack([g.dot(data, eq_hi[None, :, c], axis=1) for c in range(2)], axis=-1)   # (t, 2)
    comb_rho = np.stack([g.dot(data, rho[None, :, c], axis=1) for c in range(2)], axis=-1)
    rhs_s = g.eadd(cols[:, R:R + 2], g.emul(comb_eq, alpha))
    rhs_p = g.eadd(cols[:, R + 2:R + 4], comb_rho)
    return bool(np.array_equal(enc_s, rhs_s) and np.array_equal(enc_p, rhs_p))
