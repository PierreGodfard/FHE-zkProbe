"""Bob's computation, steps 1 to 3 of the decision bit, for a batch, with capture of everything
the proof commits: linear ciphertext, scale and shift, key switch (digits, switched
coordinates), modulus switch (quotient, remainder, carries).  Bit for bit the values of
lwe.eval_probe and zkprobe/threshold/tfhe.py (scale_and_shift, key_switch, mod_switch).

numpy: the reference.  CuPy: the two matrix products (probe matrix, key-switching key) run on
the GPU with the matvec_t kernel; the rest is host code on a few thousand numbers.
"""
from dataclasses import dataclass

import numpy as np

from .. import lwe
from ..field import P, to_np
from ..threshold import tfhe, _gl as tgl
from .layout import H0, M32

U64 = np.uint64


@dataclass
class GlueWitness:
    x: np.ndarray          # int64 (Bt, d): the committed activations (batch padded)
    x_lin: np.ndarray      # int64 (Bt, d): the activations the linear step ran on (= x if honest)
    ct: np.ndarray         # uint64 (Bt, n1): linear ciphertext tables [a_out, b_out, 0..]
    digits: np.ndarray     # int64 (Bt, n, Lk): key-switch digits
    coords: np.ndarray     # uint64 (Bt, n_s + 1): key-switched ciphertext (a', b')
    a_t: np.ndarray        # int64 (Bt, n_s): modulus-switched mask
    b_t: list              # ints (Bt): modulus-switched body
    bd: np.ndarray         # uint64 (Bt, n_b, Lk_p, DW_p)
    bc: np.ndarray         # uint64 (Bt, T_p, 256)
    bx: object             # uint64 (Bt, d_p, ab_p) or None (virtual activations)
    tm: dict               # seconds per step
    b_sc: list = None      # scaled bodies kappa * b_out + shift (python ints)
    bs: np.ndarray = None  # uint64 (Bt, n_b, 64): bits of s = p - 1 - W per key-switch coefficient
    be: np.ndarray = None  # uint64 (Bt, n_b): the borrow bit e of W + s = p - 1


def _bits(v, nbits):
    """uint64 array (...,) -> (..., nbits) bits, least significant first."""
    v = np.asarray(v, dtype=U64)
    return (v[..., None] >> np.arange(nbits, dtype=U64)) & U64(1)


def linear_step(pub, x_lin, pk, xp=np):
    """(Bt, d) signed activations -> ciphertexts (Bt, n + 1) = x^T [A | b]  mod p."""
    Bt = x_lin.shape[0]
    out = np.zeros((Bt, pub.n + 1), dtype=U64)
    if xp is np:
        for b in range(Bt):
            a, bb = lwe.eval_probe(pub.A, pub.b_vec, x_lin[b])
            out[b, :pub.n], out[b, pub.n] = a, int(bb)
    else:
        from ..cuda import kernels as K
        for b in range(Bt):
            xf = xp.asarray(tgl.from_signed(x_lin[b]))
            out[b] = to_np(K.matvec_t(pk.Ab, xf))
    return out


def canonical_digits(x, base_log2, levels):
    """THE signed digit decomposition the chain proves (int64, shape x.shape + (levels,)).

    For a canonical field element x let W = (x + G) mod p in [0, p), G = sum_{j < L-1} (B/2) B^j
    + 2^63.  The digits are the base-B digits of W (the top one holds the remaining 64 - lb (L-1)
    bits) minus B/2 (top: minus half its range): sum_j B^j d_j = W - G = x (mod p), low digits in
    [-B/2, B/2).  Every digit vector the proof accepts is the binary expansion of an integer W'
    in [0, 2^64) with W' = W (mod p) (K1) and W' <= p - 1 (W0, W1: canon_bits), hence W' = W:
    the digits are unique for every coefficient (the second representative W + p, which fits
    64 bits when W < 2^32 - 1, is refused).

    It equals tfhe.signed_decompose except when the centred value of x exceeds about
    2^63 (1 - 1/(B - 1)): there tfhe uses a top digit +B/2 and this function the representative
    shifted by -p (top digit -B/2).  Both are exact decompositions with digits of magnitude
    <= B/2; what matters is that the prover has NO choice (see the package docstring)."""
    lb, L = int(base_log2), int(levels)
    M = lb * (L - 1)
    tb = 64 - M
    if not 1 <= tb <= lb:
        raise ValueError("gadget must satisfy lb (L - 1) < 64 <= lb L")
    G = sum((1 << (lb - 1)) << (lb * j) for j in range(L - 1)) + (1 << 63)
    x = np.asarray(x, dtype=U64)
    Wv = tgl.add(x, U64(G % P))                              # (x + G) mod p, canonical
    out = np.empty(x.shape + (L,), dtype=np.int64)
    mask = U64((1 << lb) - 1)
    for j in range(L - 1):
        out[..., j] = ((Wv >> U64(lb * j)) & mask).astype(np.int64) - (1 << (lb - 1))
    out[..., L - 1] = (Wv >> U64(M)).astype(np.int64) - (1 << (tb - 1))
    return out


def key_switch_ref(ct, evk, digits_fn=canonical_digits):
    """tfhe.key_switch with the canonical digits (numpy reference, one ciphertext)."""
    params = evk.params
    dv = digits_fn(ct.a, params.ks_base_log2, params.ks_levels).reshape(-1)
    acc = tgl.signed_combo(dv @ evk.ksk_lo, dv @ evk.ksk_hi)
    return tfhe.LweCt(tgl.neg(acc[:-1]), U64((int(ct.b) - int(acc[-1])) % P))


def eval_sign_canonical(ct, evk, params, score_max):
    """Bob's computation as the chain proves it, in plain numpy, for ONE linear ciphertext:
    tfhe.scale_and_shift, key switch with canonical_digits, tfhe.mod_switch, tfhe.blind_rotate,
    tfhe.sample_extract.  Returns (ct_bit, a_tilde, b_tilde)."""
    scaled, _ = tfhe.scale_and_shift(tfhe._ct(ct), params, score_max)
    a_t, b_t = tfhe.mod_switch(key_switch_ref(scaled, evk), params.N)
    return tfhe.sample_extract(tfhe.blind_rotate(a_t, b_t, evk)), a_t, b_t


def key_switch_batch(pub, a_sc, b_sc, pk, xp=np):
    """Scaled ciphertexts -> (digits int64 (Bt, n, Lk), coords uint64 (Bt, n_s + 1))."""
    params = pub.params
    digits = canonical_digits(a_sc, params.ks_base_log2, params.ks_levels)
    return digits, switch_from_digits(pub, digits, b_sc, pk, xp)


def switch_from_digits(pub, digits, b_sc, pk=None, xp=np):
    """Key-switched ciphertexts (Bt, n_s + 1) from the digits and the scaled bodies."""
    params = pub.params
    Bt = digits.shape[0]
    dv = digits.reshape(Bt, -1)
    if xp is np:        # exact integer sums on 32-bit limbs, as tfhe.key_switch
        acc = tgl.signed_combo(dv @ pub.evk.ksk_lo, dv @ pub.evk.ksk_hi)
    else:
        from ..cuda import kernels as K
        acc = np.stack([to_np(K.matvec_t(pk.ksk, xp.asarray(tgl.from_signed(dv[b])))) for b in range(Bt)])
    coords = np.zeros((Bt, params.n_s + 1), dtype=U64)
    coords[:, :-1] = tgl.neg(acc[:, :-1])
    coords[:, -1] = tgl.sub(np.asarray(b_sc, dtype=U64), acc[:, -1])
    return coords


def coord_bits(L, coords, tm=None):
    """Modulus switch of every coordinate with its division witness.
    Returns (bc uint64 (Bt, T_p, 256), a_t int64 (Bt, n_s), b_t list)."""
    Bt, T = coords.shape
    two_n = 2 * L.N
    q = np.zeros((Bt, T), dtype=U64)
    rem = np.zeros((Bt, T), dtype=U64)
    car = np.zeros((Bt, T), dtype=U64)
    for b in range(Bt):
        if b and np.array_equal(coords[b], coords[b - 1]):     # padded copies of the last query
            q[b], rem[b], car[b] = q[b - 1], rem[b - 1], car[b - 1]
            continue
        for t in range(T):
            x = int(coords[b, t])
            qq, rr = divmod(x * two_n + P // 2, P)
            c, z = divmod(two_n * (x & M32) + H0 - qq - (rr & M32), 1 << 32)
            assert z == 0 and -2 <= c
            q[b, t], rem[b, t], car[b, t] = qq, rr, c + 2
    bc = np.zeros((Bt, L.Tp, 256), dtype=U64)
    bc[:, :T, L.X:L.X + 64] = _bits(coords, 64)
    bc[:, :T, L.R:L.R + 64] = _bits(rem, 64)
    bc[:, :T, L.S:L.S + 64] = _bits(U64(P - 1) - rem, 64)
    bc[:, :T, L.Q:L.Q + L.lq] = _bits(q, L.lq)
    bc[:, :T, L.C:L.C + L.lc] = _bits(car, L.lc)
    bc[:, :T, L.Ee] = ((rem & U64(M32)) != 0).astype(U64)
    mod = (q & U64(two_n - 1)).astype(np.int64)
    a_t = np.ascontiguousarray(mod[:, :L.n_s])
    b_t = [int(v) for v in mod[:, L.n_s]]
    bc[:, L.n_s, L.Z] = (mod[:, L.n_s] != 0).astype(U64)
    assert bool((q >> U64(L.lq) == 0).all()) and bool((car >> U64(L.lc) == 0).all())
    return bc, a_t, b_t


def digit_bits(L, digits):
    """int64 digits (Bt, n, Lk) -> bits (Bt, n_b, Lk_p, DW_p) of digit + offset."""
    Bt = digits.shape[0]
    _, _, off = L.digit_tables()
    u = digits.astype(np.int64) + np.array(off, dtype=np.int64)
    width = np.array([L.lb] * (L.Lk - 1) + [L.tb], dtype=np.int64)
    assert bool(((u >= 0) & (u < (np.int64(1) << width))).all()), "digit out of its canonical range"
    bd = np.zeros((Bt, L.nb, L.Lkp, L.DWp), dtype=U64)
    bd[:, :L.n, :L.Lk, :L.DW] = _bits(u.astype(U64), L.DW)
    return bd


def canon_bits(L, digits):
    """int64 digits (Bt, n, Lk) -> (bs uint64 (Bt, n_b, 64), be uint64 (Bt, n_b)): the bits of
    s = p - 1 - W and the borrow e = [W mod 2^32 != 0], W the 64-bit integer of the digits
    (relations W0, W1 of Layout.canon_tables).  For W > p - 1 (a cheating prover) s wraps
    mod 2^64 and the relations fail."""
    Bt = digits.shape[0]
    _, _, off = L.digit_tables()
    u = (digits.astype(np.int64) + np.array(off, dtype=np.int64)).astype(U64)
    Wv = np.zeros(u.shape[:-1], dtype=U64)
    for j in range(L.Lk):
        Wv |= u[..., j] << U64(L.lb * j)
    s = U64(P - 1) - Wv
    bs = np.zeros((Bt, L.nb, 64), dtype=U64)
    bs[:, :L.n] = _bits(s, 64)
    be = np.zeros((Bt, L.nb), dtype=U64)
    be[:, :L.n] = ((Wv & U64(M32)) != 0).astype(U64)
    return bs, be


def act_bits(L, x, allow_out_of_range=False):
    """x int64 (Bt, d) -> (Bt, d_p, ab_p): x + 2^(ab-1) in binary.  An out-of-range value is
    refused; with allow_out_of_range (tests: a cheating prover) its overflow goes into the top
    slot as a NON-BIT field element, so that every linear relation still holds."""
    ab = L.ab
    half = 1 << (ab - 1)
    u = x.astype(np.int64) + half
    bad = (u < 0) | (u >= (1 << ab))
    if bool(bad.any()) and not allow_out_of_range:
        raise ValueError("activations outside [-2^%d, 2^%d)" % (ab - 1, ab - 1))
    low = u & (half - 1)                                   # floor mod: in [0, half)
    top = (u - low) >> (ab - 1)                            # any integer; a bit iff in range
    out = np.zeros((x.shape[0], L.dp, L.abp), dtype=U64)
    out[:, :L.d, :ab - 1] = _bits(low.astype(U64), ab - 1)
    out[:, :L.d, ab - 1] = tgl.from_signed(top)
    return out


def build_glue(pub, L, x, pk, xp=np, x_lin=None, ct=None, allow_out_of_range=False):
    """Steps 1-3 for the (padded) batch x int64 (Bt, d).  x_lin / ct: cheating provers only."""
    import time
    params = pub.params
    tm = {}
    t0 = time.perf_counter()
    x = np.asarray(x, dtype=np.int64)
    x_lin = x if x_lin is None else np.asarray(x_lin, dtype=np.int64)
    Bt = x.shape[0]
    tab = np.zeros((Bt, L.n1), dtype=U64)
    if ct is None:
        tab[:, :L.n + 1] = linear_step(pub, x_lin, pk, xp)
    else:
        for b in range(Bt):
            c = tfhe._ct(ct[min(b, len(ct) - 1)])
            tab[b, :L.n], tab[b, L.n] = c.a, int(c.b)
    t1 = time.perf_counter()
    tm["linear"] = t1 - t0
    a_sc = tgl.mul(tab[:, :L.n], U64(pub.kappa % P))                       # scale_and_shift
    b_sc = [(int(v) * pub.kappa + pub.shift) % P for v in tab[:, L.n]]
    digits, coords = key_switch_batch(pub, a_sc, b_sc, pk, xp)
    t2 = time.perf_counter()
    tm["key_switch"] = t2 - t1
    bc, a_t, b_t = coord_bits(L, coords)
    t3 = time.perf_counter()
    tm["mod_switch"] = t3 - t2
    bd = digit_bits(L, digits)
    bs, be = canon_bits(L, digits)
    bx = act_bits(L, x, allow_out_of_range) if L.committed else None
    tm["bit_tables"] = time.perf_counter() - t3
    return GlueWitness(x, x_lin, tab, digits, coords, a_t, b_t, bd, bc, bx, tm, b_sc, bs, be)


def residuals(pub, L, gw):
    """Debug / tests: residuals of every linear relation of the glue on a witness, as python
    ints mod p.  Returns a dict family -> array (Bt, rows); all zero for a valid witness.
    (The K4 link and the bit-ness are not linear in the witness and are not covered here.)"""
    pat = L.patterns()
    wjk, gad, off = L.digit_tables()
    Bt = gw.ct.shape[0]
    ksk = [[int(v) for v in row] for row in pub.ksk]
    out = {k: np.zeros((Bt, L.n if k == "K1" else L.n_s + 1), dtype=object)
           for k in ("K1", "K2", "lo", "hi", "r0", "r1")}
    out["W0"] = np.zeros((Bt, L.n), dtype=object)
    out["W1"] = np.zeros((Bt, L.n), dtype=object)
    lo_w, hi_w = L.canon_tables()
    for b in range(Bt):
        dig = [[sum(wjk[j][k] * int(gw.bd[b, i, j, k]) for k in range(L.DW)) - off[j] for j in range(L.Lk)]
               for i in range(L.n)]
        for i in range(L.n):
            out["K1"][b, i] = (sum(gad[j] * dig[i][j] for j in range(L.Lk)) - pub.kappa * int(gw.ct[b, i])) % P
            bdv = [[int(gw.bd[b, i, j, k]) for k in range(L.DWp)] for j in range(L.Lkp)]
            sv = [int(v) for v in gw.bs[b, i]]
            e = int(gw.be[b, i])
            wl = sum(lo_w[j][k] * bdv[j][k] for j in range(L.Lkp) for k in range(L.DWp))
            wh = sum(hi_w[j][k] * bdv[j][k] for j in range(L.Lkp) for k in range(L.DWp))
            out["W0"][b, i] = (wl + sum(sv[k] << k for k in range(32)) - (e << 32)) % P
            out["W1"][b, i] = (wh + sum(sv[32 + k] << k for k in range(32)) + e - M32) % P
        for t in range(L.n_s + 1):
            bits = [int(v) for v in gw.bc[b, t]]
            dot = lambda p: sum(a * c for a, c in zip(p, bits))
            acc = sum(dig[i][j] * ksk[i * L.Lk + j][t] for i in range(L.n) for j in range(L.Lk))
            body = (pub.kappa * int(gw.ct[b, L.n]) + pub.shift) if t == L.n_s else 0
            out["K2"][b, t] = (dot(pat["X"]) + acc - body) % P
            out["lo"][b, t] = (dot(pat["lo"]) + L.K_LO) % P
            out["hi"][b, t] = (dot(pat["hi"]) + L.K_HI) % P
            out["r0"][b, t] = (dot(pat["r0"]) + L.K_R0) % P
            out["r1"][b, t] = (dot(pat["r1"]) + L.K_R1) % P
    return out


def extract(params, ACC):
    """Sample extraction of every query from the final accumulator slice of the witness."""
    ntt = tgl.NegacyclicNTT(params.N)
    fin = ntt.inv(np.ascontiguousarray(to_np(ACC[:, params.n_s])))        # (Bt, 2, N)
    return [tfhe.sample_extract(fin[b]) for b in range(fin.shape[0])]
