"""Sizes, block layout of the ONE committed table, and the public bit patterns of the chain.

Everything here is a function of (SignParams, d, number of queries, act_bits, activation mode)
only: the verifier never takes a size or an offset from the proof.

The committed table (2^k1 entries, base field) is the union of power-of-two blocks, sorted by
decreasing size and placed back to back, so that every block is a sub-cube (its index is a
fixed bit pattern of the high variables).  Inside every block the batch index b is the HIGHEST
variable group and the arrays are flattened in C order (last axis = lowest variables).

  D, ACC, MONO, MULT   the witness of the blind rotations (zkprobe/pbsproof_c, same shapes);
  BITS                 a super-block made of three sub-blocks that hold BITS ONLY:
    BD [Bt, n_b, Lk_p, DW_p]  key-switch digit (i, j) in binary, offset by half its range:
                              level j < Lk - 1 has lb bits, d_ij = sum_k 2^k bit_k - B/2 in
                              [-B/2, B/2); the top level has tb = 64 - lb (Lk - 1) bits and
                              offset 2^(tb-1).  The 64 bits of one coefficient are the binary
                              expansion of ONE integer W in [0, 2^64); with BS and BE below,
                              W <= p - 1, so the decomposition is canonical
                              (see witness.canonical_digits)
    BS [Bt, n_b, 64]          per key-switch coefficient: the 64 bits of s = p - 1 - W
    BE [Bt, n_b]              per key-switch coefficient: the borrow bit e of W + s = p - 1
                              (relations W0, W1 below: they prove W < p, i.e. canonicity)
    BC [Bt, T_p, 256]         switched coordinate t <= n_s (t < n_s: a'_t, t = n_s: b'): the
                              slots of one coordinate are
                                X  [0, 64)     the coordinate x as a 64-bit integer
                                R  [64, 128)   rem, the remainder of the rounding division
                                S  [128, 192)  s = p - 1 - rem
                                Q  [192, 192 + lq)   q (lq = log2(2N) + 2); low log2(2N) bits = a~_t
                                C  next lc = lq slots: carry + 2
                                E  1 slot,  Z  1 slot (used for t = n_s only)
    BX [Bt, d_p, ab_p]        (committed activations only) x_i + 2^(act_bits-1) in binary
  CT [Bt, n1]          the linear ciphertext (a_out[0..n-1], b_out, 0, ...).
n_b = pow2(n), Lk_p = pow2(ks_levels), DW_p = pow2(lb), T_p = pow2(n_s + 1), d_p = pow2(d),
ab_p = pow2(act_bits), n1 = pow2(n + 1), Bt = pow2(number of queries).
"""
import numpy as np

from ..field import P
from ..pbsproof_c import blindrot as br

U64 = np.uint64
H0 = 1 << 31                 # floor(p/2) = H0 + 2^32 * H1
H1 = (1 << 31) - 1
assert H0 + (H1 << 32) == P // 2
CW = 256                     # bit slots per switched coordinate
CW_LOG = 8
M32 = (1 << 32) - 1


def np2(n):
    return 1 << max(0, (int(n) - 1).bit_length())


def lg(n):
    n = int(n)
    if n <= 0 or n & (n - 1):
        raise ValueError("%d is not a power of two" % n)
    return n.bit_length() - 1


def _pack(sizes):
    """sizes: list of (name, log size).  Returns ({name: (offset, log size)}, total)."""
    out, off = {}, 0
    for name, s in sorted(sizes, key=lambda t: -t[1]):       # stable: ties keep the given order
        out[name] = (off, s)                                 # off is a multiple of 2^s
        off += 1 << s
    return out, off


class Layout:
    def __init__(self, params, d, count, act_bits=8, committed=True):
        if type(d) is not int or type(count) is not int or type(act_bits) is not int \
                or d < 1 or count < 1 or not 1 <= act_bits <= 16:
            raise ValueError("bad chain sizes")
        self.params = params
        self.geo = geo = br.Geometry(params, count)           # blind-rotation sizes and vectors
        self.count, self.Bt, self.lB = geo.count, geo.Bt, geo.lB
        self.committed = bool(committed)
        self.n, self.n_s, self.N = params.n, params.n_s, params.N
        self.lb, self.Lk = params.ks_base_log2, params.ks_levels
        self.tb = 64 - self.lb * (self.Lk - 1)                 # bits of the top key-switch digit
        if not 1 <= self.tb <= self.lb:
            raise ValueError("key-switch gadget must satisfy lb (Lk - 1) < 64 <= lb Lk")
        self.DW, self.DWp, self.Lkp = self.lb, np2(self.lb), np2(self.Lk)
        self.nb, self.n1, self.Tp = np2(self.n), np2(self.n + 1), np2(self.n_s + 1)
        self.d, self.dp = d, np2(d)
        self.ab, self.abp = act_bits, np2(act_bits)
        self.l2 = lg(2 * self.N)
        self.lq = self.lc = self.l2 + 2
        # slots of one coordinate
        self.X, self.R, self.S, self.Q = 0, 64, 128, 192
        self.C = self.Q + self.lq
        self.Ee = self.C + self.lc
        self.Z = self.Ee + 1
        if self.Z >= CW:
            raise ValueError("ring too large for the coordinate layout")
        # log sizes
        self.lnb, self.ln1, self.lT, self.ld = lg(self.nb), lg(self.n1), lg(self.Tp), lg(self.dp)
        self.kBD = lg(self.DWp) + lg(self.Lkp) + self.lnb + self.lB
        self.kBC = CW_LOG + self.lT + self.lB
        self.kBX = lg(self.abp) + self.ld + self.lB
        self.kBS = 6 + self.lnb + self.lB
        self.kBE = self.lnb + self.lB
        self.kCT = self.ln1 + self.lB
        self.kX = self.ld + self.lB                            # the activation table [Bt, d_p]
        subs = [("BD", self.kBD), ("BC", self.kBC), ("BS", self.kBS), ("BE", self.kBE)] \
            + ([("BX", self.kBX)] if self.committed else [])
        sub, tot = _pack(subs)
        self.kBITS = max(1, (tot - 1).bit_length())
        top, tot = _pack([("D", geo.kD), ("ACC", geo.kA), ("MONO", geo.kM), ("MULT", geo.kU),
                          ("BITS", self.kBITS), ("CT", self.kCT)])
        self.k1 = max(1, (tot - 1).bit_length())
        self.used = tot
        self.blocks = dict(top)
        base = top["BITS"][0]
        for name, (off, s) in sub.items():
            self.blocks[name] = (base + off, s)
        # MONO geometry (pbsproof_c): 2 n_p slices per query, initial monomial in slice n_p
        self.mono_rows, self.init_row = 2 * geo.n_p, geo.n_p

    def fingerprint(self):
        """The layout as a list of integers (absorbed into the transcript)."""
        out = [self.k1, self.count, self.Bt, int(self.committed), self.d, self.ab]
        for name in sorted(self.blocks):
            out += list(self.blocks[name])
        return out

    # ---- public bit patterns of one coordinate (python ints mod p, length CW)
    def patterns(self):
        two_n = 2 * self.N
        z = lambda: [0] * CW
        pX, lo, hi, r0, r1, pQ, pZ = z(), z(), z(), z(), z(), z(), z()
        for k in range(64):
            pX[self.X + k] = (1 << k) % P
        for k in range(32):
            lo[self.X + k] = two_n << k
            lo[self.R + k] = -(1 << k) % P
            hi[self.X + 32 + k] = two_n << k
            hi[self.R + 32 + k] = -(1 << k) % P
            r0[self.R + k] = r0[self.S + k] = 1 << k
            r1[self.R + 32 + k] = r1[self.S + 32 + k] = 1 << k
        for k in range(self.lq):
            lo[self.Q + k] = -(1 << k) % P
            hi[self.Q + k] = -(M32 << k) % P
        for k in range(self.lc):
            lo[self.C + k] = -(1 << (32 + k)) % P
            hi[self.C + k] = 1 << k
        r0[self.Ee] = -(1 << 32) % P
        r1[self.Ee] = 1
        for k in range(self.l2):
            pQ[self.Q + k] = 1 << k
        pZ[self.Z] = 1
        return {"X": pX, "lo": lo, "hi": hi, "r0": r0, "r1": r1, "Q": pQ, "Z": pZ}

    # constants of the four limb relations:  <bits, pattern> + const = 0
    K_LO = (H0 + (1 << 33)) % P
    K_HI = (H1 - 2) % P
    K_R0 = 0
    K_R1 = -M32 % P

    def digit_tables(self):
        """Key-switch digits.  Returns (wjk, gad, off): wjk[j][k] = weight of bit k of the digit
        of level j (2^k, 0 for the slots the top level does not use), Lk_p x DW_p; gad[j] = B^j
        mod p (0 for padded levels); off[j] = the offset subtracted from the unsigned digit."""
        wjk = [[0] * self.DWp for _ in range(self.Lkp)]
        for j in range(self.Lk):
            for k in range(self.lb if j < self.Lk - 1 else self.tb):
                wjk[j][k] = 1 << k
        gad = [pow(1 << self.lb, j, P) for j in range(self.Lk)] + [0] * (self.Lkp - self.Lk)
        off = [1 << (self.lb - 1)] * (self.Lk - 1) + [1 << (self.tb - 1)]
        return wjk, gad, off

    def canon_tables(self):
        """Canonicity of the key-switch digits (relations W0, W1).  Bit k of digit j of BD is bit
        lb j + k of W.  Returns (lo_w, hi_w), each Lk_p x DW_p python ints: lo_w[j][k] =
        2^(lb j + k) if that position is below 32 (else 0), hi_w[j][k] = 2^(lb j + k - 32) if it
        is 32 or more (else 0); unused slots get 0 in both.  With s_lo, s_hi the halves of BS and
        e the bit of BE:
            (W0)  <BD, lo_w> + s_lo - 2^32 e = 0
            (W1)  <BD, hi_w> + s_hi + e - (2^32 - 1) = 0
        Every term is below 2^34, so both hold over Z; they give W + s = (2^32 - 1) 2^32 = p - 1
        with s >= 0, i.e. W <= p - 1 (the same pattern as the remainder range r0, r1)."""
        wjk, _, _ = self.digit_tables()
        lo_w = [[0] * self.DWp for _ in range(self.Lkp)]
        hi_w = [[0] * self.DWp for _ in range(self.Lkp)]
        for j in range(self.Lk):
            for k in range(self.DWp):
                if wjk[j][k]:
                    pos = self.lb * j + k
                    if pos < 32:
                        lo_w[j][k] = 1 << pos
                    else:
                        hi_w[j][k] = 1 << (pos - 32)
        return lo_w, hi_w

    def digit_offset(self):
        """G = sum_j B^j off[j] as an integer: W = V + G for the signed value V of the digits."""
        _, _, off = self.digit_tables()
        return sum(o << (self.lb * j) for j, o in enumerate(off))
