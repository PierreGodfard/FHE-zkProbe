"""TEST-ONLY stand-in for zkprobe.pcs.basefold with the same interface.  NOT succinct, NOT
hiding: the "opening proof" contains the whole committed table.

    Params.for_security(bits=100, log_blowup=3, regime="unique")
    commit(table, params, xp=numpy) -> (Commitment, ProverState)
    open_linear(state, W, claim, tr) -> OpeningProof     proves sum_x W[x] f[x] == claim
    verify_linear(com, claim, proof, tr, w_eval, params, k=k) -> bool
    proof_size_bytes(proof)

It is binding (the commitment is the SHA-256 of the table, the verifier recomputes it) and
it exercises the verifier's ``w_eval`` exactly like the real scheme: the opening is a
degree-2 sumcheck for sum_x W(x) f(x) whose final claim is checked as W~(r) * f~(r), with
W~(r) from w_eval and f~(r) computed from the table in the proof.  It exists so that the
claim/weight logic of pbsproof_c can be developed and tested without the real PCS, and so
that a failure can be attributed to one side or the other.
"""
import hashlib
from dataclasses import dataclass

import numpy as np

from ..field import P, to_np, e_add, e_sub, e_mul, e_mul_base, e_from_base, e_sum
from ..mle import mle_eval
from .sc import sc_verify, chal

U64 = np.uint64


@dataclass(frozen=True)
class Params:
    bits: int = 100
    log_blowup: int = 3
    regime: str = "unique"

    @classmethod
    def for_security(cls, bits=100, log_blowup=3, regime="unique"):
        return cls(bits, log_blowup, regime)


@dataclass(frozen=True)
class Commitment:
    root: bytes
    k: int
    params: Params = None

    def to_bytes(self):
        return self.root + bytes([self.k])


@dataclass
class ProverState:
    commitment: Commitment
    table: np.ndarray


@dataclass
class OpeningProof:
    msgs: np.ndarray        # (k, 3, 2)
    table: np.ndarray       # the whole table (stand-in only)


def _root(table, params):
    h = hashlib.sha256(b"standin-pcs|%d|%d|%s|" % (params.bits, params.log_blowup, params.regime.encode()))
    h.update(np.ascontiguousarray(table, dtype="<u8").tobytes())
    return h.digest()


def commit(table, params, xp=np):
    t = np.ascontiguousarray(to_np(table), dtype=U64)
    k = t.shape[0].bit_length() - 1
    if t.ndim != 1 or t.shape[0] != 1 << k:
        raise ValueError("table length must be a power of two")
    com = Commitment(_root(t, params), k, params)
    return com, ProverState(com, t)


def open_linear(state, W, claim, tr):
    f = e_from_base(state.table)
    w = np.ascontiguousarray(to_np(W), dtype=U64)
    k = state.commitment.k
    assert w.shape == (1 << k, 2)
    tr.absorb("standin/com", state.commitment.to_bytes())
    tr.absorb("standin/claim", np.asarray(claim, dtype=U64))
    msgs = np.zeros((k, 3, 2), dtype=U64)
    for j in range(k):
        f0, fd = f[0::2], e_sub(f[1::2], f[0::2])
        w0, wd = w[0::2], e_sub(w[1::2], w[0::2])
        fc, wc = f0, w0
        for e in range(3):
            if e:
                fc, wc = e_add(fc, fd), e_add(wc, wd)
            msgs[j, e] = e_sum(e_mul(fc, wc), 0)
        tr.absorb("standin/round", msgs[j])
        r = chal(tr)
        f = e_add(f0, e_mul(fd, r[None, :]))
        w = e_add(w0, e_mul(wd, r[None, :]))
    return OpeningProof(msgs, state.table)


def verify_linear(com, claim, proof, tr, w_eval, params, *, k):
    try:
        if not isinstance(com, Commitment) or not isinstance(proof, OpeningProof) or type(k) is not int or com.k != k:
            return False
        t = np.asarray(proof.table)
        if t.dtype != U64 or t.shape != (1 << com.k,) or bool((t >= U64(P)).any()):
            return False
        if _root(t, params) != com.root:
            return False
        claim = np.asarray(claim, dtype=U64)
        tr.absorb("standin/com", com.to_bytes())
        tr.absorb("standin/claim", claim)
        # the round label of sc_verify is "<label>/round"; the stand-in prover uses the same
        res = _verify_rounds(proof.msgs, claim, com.k, tr)
        if res is None:
            return False
        r, final = res
        w_r = np.asarray(w_eval(r), dtype=U64)
        f_r = mle_eval(t, r, base=True) if com.k else e_from_base(t[0])
        return bool(np.array_equal(e_mul(w_r, f_r), final))
    except Exception:
        return False


def _verify_rounds(msgs, claim, k, tr):
    from .sc import interp
    msgs = np.asarray(msgs)
    if msgs.shape != (k, 3, 2) or msgs.dtype != U64 or bool((msgs >= U64(P)).any()):
        return None
    rs = np.zeros((k, 2), dtype=U64)
    for j in range(k):
        h = msgs[j]
        if not np.array_equal(e_add(h[0], h[1]), claim):
            return None
        tr.absorb("standin/round", h)
        r = chal(tr)
        rs[j] = r
        claim = interp(h, r)
    return rs, claim


def proof_size_bytes(proof):
    return int(proof.msgs.size * 8 + proof.table.size * 8)


def to_bytes(proof):
    return (np.ascontiguousarray(proof.msgs, dtype="<u8").tobytes()
            + np.ascontiguousarray(proof.table, dtype="<u8").tobytes())


def from_bytes(data, k, params):
    data = bytes(data)
    k = int(k)
    if len(data) != 8 * (6 * k + (1 << k)):
        raise ValueError("malformed stand-in opening")
    words = np.frombuffer(data, dtype="<u8").astype(U64)
    return OpeningProof(words[:6 * k].reshape(k, 3, 2).copy(), words[6 * k:].copy())
