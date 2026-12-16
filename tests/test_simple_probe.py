"""Simple zk-probe: score mode and decision-bit mode."""
import numpy as np

from zkprobe.errors import VerificationError
from zkprobe.mle import mle_eval, pad_pow2
from zkprobe.field import from_int, to_np, e_eq
from zkprobe.simple_probe import (prove_score, verify_score, plain_score,
                                  prove_bit, verify_bit, plain_decision, BitProof)
import dataclasses
from zkprobe.transcript import Transcript


def _inst(d=200, seed=0, sign=1):
    rng = np.random.default_rng(seed)
    w = rng.integers(-127, 128, d).astype(np.int8)
    x = rng.integers(-127, 128, d).astype(np.int64)
    c = -int(np.dot(w.astype(np.int64), x)) + sign * 1000
    return w, c, x


def _rejects(fn):
    try:
        fn()
    except VerificationError:
        return True
    return False


def test_complete_both_signs_and_claim():
    for sign in (1, -1):
        w, c, x = _inst(sign=sign)
        s, proof, ec = prove_score(w, c, x, Transcript(b"t"))
        assert s == plain_score(w, c, x) == sign * 1000
        assert (s >= 0) == (sign > 0)
        ec2 = verify_score(w, c, s, proof, Transcript(b"t"))
        assert e_eq(ec.value, ec2.value) and np.array_equal(ec.point, ec2.point)
        xt = pad_pow2(from_int(x), axis=0)
        assert e_eq(to_np(mle_eval(xt, ec2.point, base=True)), ec2.value)


def test_wrong_score_rejected():
    w, c, x = _inst()
    s, proof, _ = prove_score(w, c, x, Transcript(b"t"))
    assert _rejects(lambda: verify_score(w, c, s + 1, proof, Transcript(b"t")))
    assert _rejects(lambda: verify_score(w, c, -s, proof, Transcript(b"t")))
    assert _rejects(lambda: verify_score(w, c + 1, s, proof, Transcript(b"t")))


def test_tampered_round_and_y_rejected():
    w, c, x = _inst()
    s, proof, _ = prove_score(w, c, x, Transcript(b"t"))
    for j in (0, 3, proof.rounds.shape[0] - 1):
        bad = proof.rounds.copy()
        bad[j, 1, 0] ^= np.uint64(1)
        p2 = type(proof)(rounds=bad, y=proof.y)
        assert _rejects(lambda: verify_score(w, c, s, p2, Transcript(b"t")))
    y = proof.y.copy()
    y[0] ^= np.uint64(1)
    p3 = type(proof)(rounds=proof.rounds, y=y)
    assert _rejects(lambda: verify_score(w, c, s, p3, Transcript(b"t")))


def test_wrong_weights_rejected():
    w, c, x = _inst()
    s, proof, _ = prove_score(w, c, x, Transcript(b"t"))
    w2 = w.copy()
    w2[5] = w2[5] - 1 if w2[5] > -127 else w2[5] + 1
    assert _rejects(lambda: verify_score(w2, c, s, proof, Transcript(b"t")))


def test_pooling():
    rng = np.random.default_rng(1)
    d, T, nt = 96, 8, 5
    w = rng.integers(-127, 128, d).astype(np.int8)
    X = rng.integers(-127, 128, (T, d)).astype(np.int64)
    s, proof, ec = prove_score(w, 7, None, Transcript(b"t"), X=X, n_tokens=nt)
    assert s == plain_score(w, 7, X[:nt].sum(0))
    ec2 = verify_score(w, 7, s, proof, Transcript(b"t"), T=T, n_tokens=nt)
    Xt = pad_pow2(from_int(X), axis=1).reshape(-1)
    assert e_eq(to_np(mle_eval(Xt, ec2.point, base=True)), ec2.value)
    assert _rejects(lambda: verify_score(w, 7, s, proof, Transcript(b"t"), T=T, n_tokens=nt + 1))


def test_bit_complete_both_signs_and_decision():
    for sign, off in ((1, 1000), (-1, 1000), (1, 0), (-1, 1)):
        w, c, x = _inst(sign=sign)
        c = c - sign * 1000 + sign * off
        z, proof, ec = prove_bit(w, c, x, Transcript(b"t"))
        assert z == plain_decision(w, c, x) == (1 if plain_score(w, c, x) >= 0 else 0)
        assert z == (1 if sign > 0 else 0)
        ec2 = verify_bit(w, c, z, proof, Transcript(b"t"))
        assert e_eq(ec.value, ec2.value) and np.array_equal(ec.point, ec2.point)
        xt = pad_pow2(from_int(x), axis=0)
        assert e_eq(to_np(mle_eval(xt, ec2.point, base=True)), ec2.value)


def test_bit_flipped_bit_rejected():
    for sign in (1, -1):
        w, c, x = _inst(sign=sign)
        z, proof, _ = prove_bit(w, c, x, Transcript(b"t"))
        # honest proof, verifier told the other bit
        assert _rejects(lambda: verify_bit(w, c, 1 - z, proof, Transcript(b"t")))
        # prover claims the other bit with the honest witness bits
        z2, p2, _ = prove_bit(w, c, x, Transcript(b"t"), _z=1 - z)
        assert z2 == 1 - z
        assert _rejects(lambda: verify_bit(w, c, z2, p2, Transcript(b"t")))
        # prover claims the other bit with the bits of the other encoding of |s|
        s = plain_score(w, c, x)
        m = s if z == 0 else -1 - s          # not in [0, 2^k): take it mod 2^30
        bits = np.zeros(32, dtype=np.uint64)
        bits[:30] = [((m % (1 << 30)) >> j) & 1 for j in range(30)]
        z3, p3, _ = prove_bit(w, c, x, Transcript(b"t"), _z=1 - z, _bits=bits)
        assert _rejects(lambda: verify_bit(w, c, z3, p3, Transcript(b"t")))


def test_bit_non_bit_witness_rejected():
    w, c, x = _inst(sign=1)                  # s = 1000 = 2 * 500
    bits = np.zeros(32, dtype=np.uint64)
    bits[:30] = [(500 >> j) & 1 for j in range(30)]
    bits = bits * np.uint64(2)               # entries in {0, 2}: same linear value
    z, proof, _ = prove_bit(w, c, x, Transcript(b"t"), _bits=bits)
    assert _rejects(lambda: verify_bit(w, c, z, proof, Transcript(b"t")))
    # a wrong sign made "consistent" with a non-bit entry: s = -1000 claimed z = 1
    w, c, x = _inst(sign=-1)
    bits = np.zeros(32, dtype=np.uint64)
    bits[0] = np.uint64((-1000) % 18446744069414584321)
    z, proof, _ = prove_bit(w, c, x, Transcript(b"t"), _bits=bits, _z=1)
    assert _rejects(lambda: verify_bit(w, c, 1, proof, Transcript(b"t")))
    # padding entries (index >= k) must not carry weight but must be bits
    w, c, x = _inst(sign=1)
    bits = np.zeros(32, dtype=np.uint64)
    bits[:30] = [(1000 >> j) & 1 for j in range(30)]
    bits[31] = 5
    z, proof, _ = prove_bit(w, c, x, Transcript(b"t"), _bits=bits)
    assert _rejects(lambda: verify_bit(w, c, z, proof, Transcript(b"t")))


def test_bit_tampered_opening_rejected():
    w, c, x = _inst()
    z, proof, _ = prove_bit(w, c, x, Transcript(b"t"))
    verify_bit(w, c, z, proof, Transcript(b"t"))
    for name in ("u", "u_prox", "columns"):
        op = dataclasses.replace(proof.opening)
        a = getattr(op, name).copy()
        a.reshape(-1)[0] ^= np.uint64(1)
        setattr(op, name, a)
        p2 = dataclasses.replace(proof, opening=op)
        assert _rejects(lambda: verify_bit(w, c, z, p2, Transcript(b"t"))), name
    yb = proof.yb.copy()
    yb[0] ^= np.uint64(1)
    assert _rejects(lambda: verify_bit(w, c, z, dataclasses.replace(proof, yb=yb), Transcript(b"t")))
    com = dataclasses.replace(proof.com, root=bytes(32))
    assert _rejects(lambda: verify_bit(w, c, z, dataclasses.replace(proof, com=com), Transcript(b"t")))
    com = dataclasses.replace(proof.com, queries=1)
    assert _rejects(lambda: verify_bit(w, c, z, dataclasses.replace(proof, com=com), Transcript(b"t")))


def test_bit_tampered_round_rejected():
    w, c, x = _inst()
    z, proof, _ = prove_bit(w, c, x, Transcript(b"t"))
    for j in (0, 3, proof.rounds.shape[0] - 1):
        for t in (0, 1, 2):
            bad = proof.rounds.copy()
            bad[j, t, 0] ^= np.uint64(1)
            p2 = dataclasses.replace(proof, rounds=bad)
            assert _rejects(lambda: verify_bit(w, c, z, p2, Transcript(b"t"))), (j, t)
    for j in range(proof.brounds.shape[0]):
        bad = proof.brounds.copy()
        bad[j, 2, 0] ^= np.uint64(1)
        p2 = dataclasses.replace(proof, brounds=bad)
        assert _rejects(lambda: verify_bit(w, c, z, p2, Transcript(b"t")))
    y = proof.y.copy()
    y[1] ^= np.uint64(1)
    assert _rejects(lambda: verify_bit(w, c, z, dataclasses.replace(proof, y=y), Transcript(b"t")))
    assert _rejects(lambda: verify_bit(w, c + 1, z, proof, Transcript(b"t")))


def test_bit_pooling():
    rng = np.random.default_rng(1)
    d, T, nt = 96, 8, 5
    w = rng.integers(-127, 128, d).astype(np.int8)
    X = rng.integers(-127, 128, (T, d)).astype(np.int64)
    for c in (10 ** 7, -10 ** 7):
        z, proof, ec = prove_bit(w, c, None, Transcript(b"t"), X=X, n_tokens=nt)
        assert z == plain_decision(w, c, X[:nt].sum(0)) == (1 if c > 0 else 0)
        ec2 = verify_bit(w, c, z, proof, Transcript(b"t"), T=T, n_tokens=nt)
        Xt = pad_pow2(from_int(X), axis=1).reshape(-1)
        assert e_eq(to_np(mle_eval(Xt, ec2.point, base=True)), ec2.value)
        assert _rejects(lambda: verify_bit(w, c, 1 - z, proof, Transcript(b"t"), T=T, n_tokens=nt))


def test_score_shifted_by_p_rejected():
    """Reviewer's forgery: claimed score s + k*p has the same residue as s."""
    from zkprobe.field import P, e_from_base
    from zkprobe.sumcheck import prove_product_sumcheck
    from zkprobe import simple_probe as sp
    rng = np.random.default_rng(1)
    d = 64
    w = rng.integers(-127, 128, size=d).astype(np.int64)
    x = rng.integers(-100, 100, size=d).astype(np.int64)
    c = 0
    if plain_score(w, c, x) >= 0:
        x = -x
    s = plain_score(w, c, x)
    assert s < 0

    def forge(s_claim):
        t = Transcript(b"t")
        wh = sp._check_w(w)
        sp._absorb(t, wh, c, s_claim, 1, 1, "activations", sp.ACT_BITS)
        xx = pad_pow2(from_int(x), axis=0)
        g = e_from_base(pad_pow2(from_int(wh.astype(np.int64)), axis=0))
        claim = np.array([(s_claim - c) % P, 0], dtype=np.uint64)
        msgs, r, y, _ = prove_product_sumcheck(xx, g, claim, t, label="simple/sumcheck")
        return sp.SimpleProof(rounds=msgs, y=y)

    verify_score(w, c, s, forge(s), Transcript(b"t"))          # the forger is a valid prover
    for s_claim in (s + P, s + 5 * P, s - P):
        pr = forge(s_claim)
        assert _rejects(lambda: verify_score(w, c, s_claim, pr, Transcript(b"t")))
    pr = forge(s)
    for bad in (float(s), np.int64(s), str(s), True):
        assert _rejects(lambda: verify_score(w, c, bad, pr, Transcript(b"t")))
    assert _rejects(lambda: verify_score(w, 1 << 61, s, pr, Transcript(b"t")))


def test_bit_padding_must_be_zero():
    w, c, x = _inst(d=64, seed=3)
    s = plain_score(w, c, x)
    m_int = s if s >= 0 else -1 - s
    bits = np.zeros(32, dtype=np.uint64)
    bits[:30] = [(m_int >> j) & 1 for j in range(30)]
    z, proof, _ = prove_bit(w, c, x, Transcript(b"t"), _bits=bits)
    verify_bit(w, c, z, proof, Transcript(b"t"))
    for j in (30, 31):
        b2 = bits.copy(); b2[j] = 1
        z, proof, _ = prove_bit(w, c, x, Transcript(b"t"), _bits=b2)
        assert _rejects(lambda: verify_bit(w, c, z, proof, Transcript(b"t")))



# =============================================================================
# zero-knowledge decision-bit mode (prove_bit_zk / verify_bit_zk)
# =============================================================================
import copy                                                        # noqa: E402
from zkprobe import simple_probe as sp                             # noqa: E402
from zkprobe.field import P                                        # noqa: E402
from zkprobe.pcs.ligero import PCSParams                           # noqa: E402
from zkprobe.simple_probe import (prove_bit_zk, verify_bit_zk, MaskedActivations, zk_bits,   # noqa: E402
                                  prove_bit_zk_committed, verify_bit_zk_committed)

CTX = b"alice-nonce-0001|gemma-2-9b|layer-20"
_ta, _aa, _ea, _es, _em, _esc, _einv = sp._t, sp._a, sp._ea, sp._es, sp._em, sp._esc, sp._einv


def _zk_inst(S, d=200, seed=0):
    """Random 8-bit instance with score <w, x> + c = S exactly."""
    rng = np.random.default_rng(seed)
    w = rng.integers(-127, 128, d).astype(np.int8)
    x = rng.integers(-128, 128, d).astype(np.int64)
    return w, S - int(np.dot(w.astype(np.int64), x)), x


def _zk_run(w, c, X, cheat=None, ctx=CTX, pcs=None, label=b"zk"):
    """Bob: bind the masked activation polynomial, prove, discharge the claim."""
    acts = MaskedActivations.commit(X, pcs)
    tp = Transcript(label)
    acts.bind(tp)
    bits, proof, claim = prove_bit_zk(w, c, np.asarray(X), acts.mask, tp, ctx,
                                      pcs_params=pcs, _cheat=cheat)
    return bits, proof, claim, acts.discharge(claim, tp), acts


def _zk_check(w, c, bits, proof, opening, acts, T=1, ctx=CTX, pcs=None, label=b"zk"):
    """Alice: the bit proof, then the claim on the masked activations.
    Returns the claim; raises VerificationError."""
    av = MaskedActivations.for_verifier(acts.root, T, len(w), pcs)
    tv = Transcript(label)
    av.bind(tv)
    claim = verify_bit_zk(w, c, bits, proof, tv, ctx, T=T, pcs_params=pcs)
    av.verify(claim, opening, tv)
    return claim


def _zk_rejected(w, c, X, cheat, bits=None, T=1):
    """True iff Alice rejects the proof a cheating prover produces."""
    b, proof, _, opening, acts = _zk_run(w, c, X, cheat=cheat)
    return _rejects(lambda: _zk_check(w, c, b if bits is None else bits, proof, opening, acts, T=T))


def _bit_table(sh, value):
    """[Tp, nb] table whose row 0 holds the nb low bits of ``value`` (T = 1)."""
    out = np.zeros((sh.Tp, sh.nb), dtype=np.uint64)
    out[0] = [(value >> j) & 1 for j in range(sh.nb)]
    return out


def test_zk_complete_random_and_boundary_scores():
    # scores at the threshold (s = t - 1, t, t + 1 in the <w, x> >= t convention) and away from it
    for i, S in enumerate((-1, 0, 1, 1000, -1000, 123456, -98765)):
        w, c, x = _zk_inst(S, seed=i)
        bit, proof, claim, opening, acts = _zk_run(w, c, x)
        assert bit == (1 if S >= 0 else 0) == plain_decision(w, c, x)
        ec = _zk_check(w, c, bit, proof, opening, acts)
        assert np.array_equal(ec.point, claim.point) and e_eq(ec.value, claim.value)
        # the claim is a true statement about the masked table A^ = [x | R] ...
        table = np.concatenate([pad_pow2(from_int(x), axis=0), acts.mask])
        assert ec.point.shape == (9, 2) and e_eq(to_np(mle_eval(table, ec.point, base=True)), ec.value)
        # ... and the value handed over is not the evaluation of x alone
        assert not e_eq(to_np(mle_eval(pad_pow2(from_int(x), axis=0), ec.point[:8], base=True)), ec.value)
    # extreme scores: every weight and activation at the end of its range
    d = 64
    lo_w, lo_x, hi_x = np.full(d, -128, np.int8), np.full(d, -128, np.int64), np.full(d, 127, np.int64)
    hi_w = np.full(d, 128, np.int64)                       # +128 is allowed (the bound uses 128)
    cases = [(lo_w, 0, lo_x, d * 16384),                   # max of <w, x> = the public bound, c = 0
             (hi_w, 0, lo_x, -d * 16384),                  # S = -bound: the most negative score there is
             (hi_w, -((1 << 20) - 1), lo_x, -((1 << 21) - 1)),   # S = -bound = -(2^K - 1)
             (lo_w, 0, hi_x, -d * 16256),                  # min of <w, x>
             (lo_w, (1 << 20) - 1, lo_x, (1 << 21) - 1),   # S = bound = 2^K - 1: all K low bits set
             (lo_w, -(1 << 20), hi_x, -d * 16256 - (1 << 20)),
             (lo_w, 1 << 31, hi_x, None), (lo_w, -(1 << 31), lo_x, None),      # K = 32: no padding cell
             (lo_w, 1 << 40, hi_x, None), (lo_w, -(1 << 40), lo_x, None),      # K = 41: 64-cell bit table
             (lo_w, 1 << 60, hi_x, None), (lo_w, -(1 << 60), lo_x, None)]      # largest |c| allowed
    for w, c, x, S in cases:
        assert S is None or plain_score(w, c, x) == S
        bit, proof, claim, opening, acts = _zk_run(w, c, x)
        assert bit == plain_decision(w, c, x)
        _zk_check(w, c, bit, proof, opening, acts)
        assert _rejects(lambda: _zk_check(w, c, 1 - bit, proof, opening, acts))
    assert sp._ZKShape(d, 1, 1 << 40, 8).nb == 64 and sp._ZKShape(d, 1, 0, 8).kbits == 21
    assert sp._ZKShape(d, 1, 1 << 31, 8).kbits == sp._ZKShape(d, 1, 1 << 31, 8).nb == 32
    # sizes where the bit part has more variables than the activation part
    for d in (2, 3, 40):
        w, c, x = _zk_inst(5, d=d, seed=d)
        bit, proof, claim, opening, acts = _zk_run(w, c, x)
        _zk_check(w, c, bit, proof, opening, acts)
    # the honest prover refuses activations outside the signed 8-bit range, and d = 1
    w, c, x = _zk_inst(5)
    x2 = x.copy(); x2[3] = 128
    try:
        prove_bit_zk(w, c, x2, sp._zk._rand_field((256,)), Transcript(b"zk"), CTX)
        raise AssertionError("out-of-range activations accepted by the prover")
    except ValueError:
        pass
    assert _rejects(lambda: sp._ZKShape(1, 1, 0, 8))
    # non-integer activations and an all-zero mask are refused by the prover
    for bad_x, bad_mask in ((x.astype(np.float64), sp._zk._rand_field((256,))),
                            (x, np.zeros(256, dtype=np.uint64))):
        try:
            prove_bit_zk(w, c, bad_x, bad_mask, Transcript(b"zk"), CTX)
            raise AssertionError("bad prover input accepted")
        except ValueError:
            pass
    try:
        MaskedActivations.commit(x.astype(np.float64))
        raise AssertionError("float activations committed")
    except ValueError:
        pass
    # the verifier-side stand-in checks its own sizes
    root = MaskedActivations.commit(x).root
    for T_, d_ in ((0, 200), (-3, 200), (1, 0), (1, 1), (1, 1 << 300), (1 << 17, 200), (True, 200), (1, 200.0)):
        assert _rejects(lambda: MaskedActivations.for_verifier(root, T_, d_)), (T_, d_)
    # scalar helper: exact on tuples whose coordinates lie on both sides of 2^63
    big = (8291646586825371460, 12019768873862893665)
    assert sp._t(big) == big and sp._t(np.array(big, dtype=np.uint64)) == big
    assert sp._eq_point([big], [big]) == sp._eq_point(np.array([big], dtype=np.uint64), np.array([big], dtype=np.uint64))


def test_zk_tokens():
    rng = np.random.default_rng(5)
    for d, T in ((96, 5), (40, 16), (7, 3)):
        w = rng.integers(-127, 128, d).astype(np.int8)
        X = rng.integers(-128, 128, (T, d)).astype(np.int64)
        c = -int(np.median(X @ w.astype(np.int64)))          # mixed bits
        bits, proof, claim, opening, acts = _zk_run(w, c, X)
        assert bits == zk_bits(w, c, X) and 0 < sum(bits) < T
        ec = _zk_check(w, c, bits, proof, opening, acts, T=T)
        half = pad_pow2(pad_pow2(from_int(X), axis=1), axis=0).reshape(-1)
        assert e_eq(to_np(mle_eval(np.concatenate([half, acts.mask]), ec.point, base=True)), ec.value)
        for t in (0, T // 2, T - 1):                         # one wrong bit anywhere is rejected
            bad = list(bits); bad[t] ^= 1
            assert _rejects(lambda: _zk_check(w, c, tuple(bad), proof, opening, acts, T=T))
        assert _rejects(lambda: _zk_check(w, c, bits[:-1], proof, opening, acts, T=T - 1))
        assert _rejects(lambda: _zk_check(w, c, bits + (0,), proof, opening, acts, T=T + 1))
        # a prover lying about one token
        lie = list(bits); lie[1] ^= 1
        for cheat in (dict(z=lie), dict(z=lie, carry=True), dict(z=lie, carry=True, absorb="qr")):
            assert _zk_rejected(w, c, X, cheat, T=T)


def test_zk_flipped_bit_rejected():
    for S in (1000, -1000, 0, -1):
        w, c, x = _zk_inst(S, seed=abs(S))
        z = 1 if S >= 0 else 0
        bit, proof, claim, opening, acts = _zk_run(w, c, x)
        assert bit == z
        # honest proof, Alice told the other bit
        assert _rejects(lambda: _zk_check(w, c, 1 - z, proof, opening, acts))
        # Bob claims the other bit: honest witness; then with every round check forced to
        # pass (the final check must catch it); then with the final check forced too, by
        # lying about q(r) (the opening of q must catch it)
        assert _zk_rejected(w, c, x, dict(z=(1 - z,)))
        assert _zk_rejected(w, c, x, dict(z=(1 - z,), carry=True))
        assert _zk_rejected(w, c, x, dict(z=(1 - z,), carry=True, absorb="qr"))
        # ... or by lying about the evaluation of the activations.  verify_bit_zk alone
        # then ACCEPTS: the lie sits in the claim it returns, and the binding of the
        # activation polynomial is what refuses it.  (This is the interface contract:
        # the bit is only as good as the discharge of the returned claim.)
        b2, p2, _, op2, acts2 = _zk_run(w, c, x, cheat=dict(z=(1 - z,), carry=True, absorb="y"))
        av = MaskedActivations.for_verifier(acts2.root, 1, len(w))
        tv = Transcript(b"zk")
        av.bind(tv)
        ec = verify_bit_zk(w, c, 1 - z, p2, tv, CTX)
        assert _rejects(lambda: av.verify(ec, op2, tv))
        # the committed bits of the other encoding (low K bits of s + z 2^K instead of s + (1 - z) 2^K)
        sh = sp._ZKShape(len(w), 1, c, 8)
        tab = _bit_table(sh, (S + z * (1 << sh.kbits)) % (1 << sh.kbits))
        for cheat in (dict(z=(1 - z,), bits=tab), dict(z=(1 - z,), bits=tab, carry=True, absorb="qr")):
            assert _zk_rejected(w, c, x, cheat)


def test_zk_score_shifted_by_multiples_of_p_rejected():
    """The forgery found in score mode (a score proven only mod p), tried
    against the committed bits: the integer the bits would have to encode is
    s + k p (+ 2^K), which has no K-bit representation."""
    for S in (-1000, -1, 0, 777):
        w, c, x = _zk_inst(S, d=64, seed=abs(S) + 1)
        z = 1 if S >= 0 else 0
        sh = sp._ZKShape(len(w), 1, c, 8)
        K = sh.kbits
        for k in (1, 2, 5, -1, -3):
            # the prover simply believes the score is s + k p
            for extra in ({}, dict(carry=True, absorb="qr")):
                assert _zk_rejected(w, c, x, dict(scores=[S + k * P], **extra))
            for zc in (0, 1):
                target = S + k * P + (1 - zc) * (1 << K)       # what sum_j 2^j b_j must be, mod p
                tables = [_bit_table(sh, target % (1 << K)),   # its K low bits
                          _bit_table(sh, target % (1 << sh.nb)),   # spilling into the padding cells
                          _bit_table(sh, 0)]
                tables[2][0, 0] = target % P                   # one cell holding the whole residue
                honest = _bit_table(sh, S + (1 - z) * (1 << K))
                for tab in tables:
                    if zc == z and np.array_equal(tab, honest):
                        continue                               # (s = 0: the residue cell IS the honest table)
                    for extra in ({}, dict(carry=True), dict(carry=True, absorb="qr")):
                        assert _zk_rejected(w, c, x, dict(z=(zc,), bits=tab, **extra)), (S, k, zc)
    # the residue cell satisfies the LINEAR relation in the field: only the bit check stops it
    w, c, x = _zk_inst(-1000, d=64, seed=9)
    sh = sp._ZKShape(64, 1, c, 8)
    tab = _bit_table(sh, 0)
    tab[0, 0] = (-1000) % P                                    # claims z = 1 with "m = s mod p"
    assert _zk_rejected(w, c, x, dict(z=(1,), bits=tab))


def test_zk_non_bit_values_rejected():
    S = 1000
    w, c, x = _zk_inst(S, seed=4)
    sh = sp._ZKShape(len(w), 1, c, 8)
    lin = lambda tab: sum(int(v) << j for j, v in enumerate(tab[0, :sh.kbits])) % P
    assert not _zk_rejected(w, c, x, dict(bits=_bit_table(sh, S)))     # the hook is not the reason
    # tables that satisfy the LINEAR relation sum_j 2^j b_j = s in the field with a non-bit cell
    twos = _bit_table(sh, S // 2) * np.uint64(2)               # cells in {0, 2}
    three = _bit_table(sh, S - 24)                             # 976 has bit 3 clear; cell 3 := 3
    three[0, 3] = 3
    minus = _bit_table(sh, S + 2)                              # 1002 has bit 0 clear; cell 0 := -2
    minus[0, 0] = P - 2
    huge = _bit_table(sh, 0)                                   # one cell: s / 2^5 as a field element
    huge[0, 5] = S * pow(32, P - 2, P) % P
    for tab in (twos, three, minus, huge):
        assert lin(tab) == S
        for extra in ({}, dict(carry=True), dict(carry=True, absorb="qr")):
            assert _zk_rejected(w, c, x, dict(bits=tab, **extra))
    # padding cells (index >= K) carry no power of two; they must be zero all the same
    for j, v in ((sh.nb - 1, 1), (sh.kbits, 1), (sh.kbits, 5), (sh.nb - 1, P - 1)):
        tab = _bit_table(sh, S)
        tab[0, j] = v
        for extra in ({}, dict(carry=True), dict(carry=True, absorb="qr")):
            assert _zk_rejected(w, c, x, dict(bits=tab, **extra)), (j, v)


def test_zk_decomposition_of_another_score_rejected():
    for S in (1000, -1000):
        w, c, x = _zk_inst(S, seed=7)
        z = 1 if S >= 0 else 0
        sg = 1 if S >= 0 else -1
        for S2 in (S + 1, S - 1, S + sg * 1024, 2 * S, S + sg * (1 << 20)):   # same sign as S
            assert (S2 >= 0) == (S >= 0)
            for extra in ({}, dict(carry=True), dict(carry=True, absorb="qr")):
                assert _zk_rejected(w, c, x, dict(scores=[S2], **extra))
        # activations of another score under the honest bits of S: prove with x, commit bits of S,
        # but bind (commit to) a different activation vector
        x2 = x.copy(); x2[0] = x2[0] - 1 if x2[0] > -128 else x2[0] + 1
        acts = MaskedActivations.commit(x2)
        tp = Transcript(b"zk")
        acts.bind(tp)
        bit, proof, claim = prove_bit_zk(w, c, x, acts.mask, tp, CTX)
        opening = acts.discharge(claim, tp)
        assert bit == z
        assert _rejects(lambda: _zk_check(w, c, bit, proof, opening, acts))


def _bump(a, idx):
    a = np.array(a, copy=True)
    a[idx] = (int(a[idx]) + 1) % P
    return a


def test_zk_tampered_proof_rejected():
    w, c, x = _zk_inst(-321, seed=11)
    bit, proof, claim, opening, acts = _zk_run(w, c, x)
    _zk_check(w, c, bit, proof, opening, acts)
    bad = []
    for name in ("Q", "y", "yb", "qr"):
        for i in (0, 1):
            bad.append((name, dataclasses.replace(proof, **{name: _bump(getattr(proof, name), i)})))
    for j in range(proof.rounds3.shape[0]):
        for zz in range(4):
            bad.append(("rounds3", dataclasses.replace(proof, rounds3=_bump(proof.rounds3, (j, zz, j % 2)))))
    for j in range(proof.rounds2.shape[0]):
        for zz in range(3):
            bad.append(("rounds2", dataclasses.replace(proof, rounds2=_bump(proof.rounds2, (j, zz, j % 2)))))
    bad.append(("root_b", dataclasses.replace(proof, root_b=bytes(32))))
    bad.append(("root_q", dataclasses.replace(proof, root_q=proof.root_b)))
    bad.append(("swap roots", dataclasses.replace(proof, root_b=proof.root_q, root_q=proof.root_b)))
    bad.append(("swap openings", dataclasses.replace(proof, open_b=proof.open_q, open_q=proof.open_b)))
    for which in ("open_b", "open_q"):
        op = getattr(proof, which)
        for name in ("s", "u_star", "u_prox", "columns"):
            arr = getattr(op, name)
            for idx in ((0,) * arr.ndim, tuple(n - 1 for n in arr.shape)):
                bad.append((which + "." + name, dataclasses.replace(
                    proof, **{which: dataclasses.replace(op, **{name: _bump(arr, idx)})})))
        salts = list(op.salts); salts[5] = bytes(32)
        bad.append((which + ".salts", dataclasses.replace(proof, **{which: dataclasses.replace(op, salts=salts)})))
        paths = [list(q) for q in op.paths]; paths[7][2] = bytes(32)
        bad.append((which + ".paths", dataclasses.replace(proof, **{which: dataclasses.replace(op, paths=paths)})))
        bad.append((which + " missing", dataclasses.replace(proof, **{which: None})))
    for name, p2 in bad:
        assert _rejects(lambda: _zk_check(w, c, bit, p2, opening, acts)), name
    assert len(bad) >= 60
    # the opening of the masked activations
    for name in ("s", "u_star", "u_prox", "columns"):
        op = dataclasses.replace(opening, **{name: _bump(getattr(opening, name), (0,) * getattr(opening, name).ndim)})
        assert _rejects(lambda: _zk_check(w, c, bit, proof, op, acts)), name
    other = MaskedActivations.commit(x)
    assert _rejects(lambda: _zk_check(w, c, bit, proof, opening, other))     # another commitment root


def test_zk_replay_and_statement_binding():
    w, c, x = _zk_inst(77, seed=12)
    bit, proof, claim, opening, acts = _zk_run(w, c, x)
    _zk_check(w, c, bit, proof, opening, acts)
    # replay under another context (another nonce, model or layer)
    for ctx in (b"alice-nonce-0002|gemma-2-9b|layer-20", b"alice-nonce-0001|gemma-2-9b|layer-21", CTX + b"\x00"):
        assert _rejects(lambda: _zk_check(w, c, bit, proof, opening, acts, ctx=ctx))
    # a context is mandatory: bytes, at least 16 of them
    for ctx in (b"", b"short", None, "alice-nonce-0001|gemma-2-9b|layer-20", bytearray(CTX)):
        assert _rejects(lambda: _zk_check(w, c, bit, proof, opening, acts, ctx=ctx))
    # other statement: threshold, weights, transcript label, token count
    assert _rejects(lambda: _zk_check(w, c + 1, bit, proof, opening, acts))
    assert _rejects(lambda: _zk_check(w, c - 1, bit, proof, opening, acts))
    w2 = w.copy(); w2[5] = w2[5] - 1 if w2[5] > -127 else w2[5] + 1
    assert _rejects(lambda: _zk_check(w2, c, bit, proof, opening, acts))
    assert _rejects(lambda: _zk_check(w, c, bit, proof, opening, acts, label=b"other"))
    assert _rejects(lambda: _zk_check(w, c, (bit, bit), proof, opening, acts, T=2))
    assert _rejects(lambda: _zk_check(w[:-1], c, bit, proof, opening, acts))
    # the claimed bit must be a plain int in {0, 1}
    for b in (True, np.int64(bit), float(bit), str(bit), 2, -1, None, [bit, bit]):
        assert _rejects(lambda: _zk_check(w, c, b, proof, opening, acts)), repr(b)
    # c and w outside the public ranges
    assert _rejects(lambda: _zk_check(w, (1 << 60) + 1, bit, proof, opening, acts))
    assert _rejects(lambda: _zk_check(w.astype(np.int64) * 2, c, bit, proof, opening, acts))


def test_zk_verifier_pins_sizes_and_parameters():
    w, c, x = _zk_inst(-5, seed=13)
    weak = PCSParams(queries=8)
    bit, proof, claim, opening, acts = _zk_run(w, c, x, pcs=weak)
    _zk_check(w, c, bit, proof, opening, acts, pcs=weak)           # Alice's own (bad) choice
    assert _rejects(lambda: _zk_check(w, c, bit, proof, opening, acts))        # her default: 241 queries
    for pcs in (PCSParams(queries=0), PCSParams(blowup=1), PCSParams(queries=True), PCSParams(m1=1),
                PCSParams(queries=8.0)):
        assert _rejects(lambda: _zk_check(w, c, bit, proof, opening, acts, pcs=pcs))
    bit, proof, claim, opening, acts = _zk_run(w, c, x)
    _zk_check(w, c, bit, proof, opening, acts)
    # proof-supplied shapes, types and non-canonical field elements
    r3, r2 = proof.rounds3, proof.rounds2
    variants = [dataclasses.replace(proof, rounds3=np.concatenate([r3, r3[:1]])),
                dataclasses.replace(proof, rounds3=r3[:-1], rounds2=np.concatenate([r3[-1:, :3], r2])),
                dataclasses.replace(proof, rounds3=r3[:, :3]),
                dataclasses.replace(proof, rounds2=r2[:-1]),
                dataclasses.replace(proof, rounds3=r3.astype(np.int64)),
                dataclasses.replace(proof, rounds3=r3.astype(object)),
                dataclasses.replace(proof, Q=proof.Q.tolist()),
                dataclasses.replace(proof, y=np.concatenate([proof.y, proof.y])),
                dataclasses.replace(proof, root_b=memoryview(proof.root_b)),
                dataclasses.replace(proof, root_b=proof.root_b.hex()),
                dataclasses.replace(proof, root_b=proof.root_b + b"\x00"),
                dataclasses.replace(proof, root_q=sp._zk.ZKCommitment(proof.root_q, 7, 1, 6, 4, 0))]
    for i, p2 in enumerate(variants):
        assert _rejects(lambda: _zk_check(w, c, bit, p2, opening, acts)), i
    assert _rejects(lambda: _zk_check(w, c, bit, None, opening, acts))
    # (a bytearray root is normalised to bytes by zkprobe/canon.py: same value, accepted)
    _zk_check(w, c, bit, dataclasses.replace(proof, root_b=bytearray(proof.root_b)), opening, acts)
    for name in ("Q", "y", "yb", "qr", "rounds3", "rounds2"):
        a = np.array(getattr(proof, name), copy=True)
        a.reshape(-1)[0] = np.uint64(P)                            # 0 written as p
        try:
            _zk_check(w, c, bit, dataclasses.replace(proof, **{name: a}), opening, acts)
            raise AssertionError("non-canonical %s accepted" % name)
        except VerificationError as exc:
            assert "non-canonical" in str(exc), name
    for which in ("open_b", "open_q"):
        op = getattr(proof, which)
        for name in ("s", "u_star", "u_prox", "columns"):
            a = np.array(getattr(op, name), copy=True)
            a.reshape(-1)[0] = np.uint64(P + 3)
            p2 = dataclasses.replace(proof, **{which: dataclasses.replace(op, **{name: a})})
            assert _rejects(lambda: _zk_check(w, c, bit, p2, opening, acts)), (which, name)
    # the same proof must not verify for another d with the same padded size, or other act_bits
    av = MaskedActivations.for_verifier(acts.root, 1, len(w))
    tv = Transcript(b"zk"); av.bind(tv)
    assert _rejects(lambda: verify_bit_zk(w, c, bit, proof, tv, CTX, act_bits=9))
    assert _rejects(lambda: MaskedActivations.for_verifier(acts.root[:31], 1, len(w)))


def _field_elements(proof, opening=None):
    arrs = [proof.Q, proof.rounds3, proof.rounds2, proof.y, proof.yb, proof.qr]
    for op in (proof.open_b, proof.open_q) + (() if opening is None else (opening,)):
        arrs += [op.s, op.u_star, op.u_prox, op.columns]
    pairs = set()
    for a in arrs:
        a = np.asarray(a)
        if a.shape[-1] == 2:
            pairs.update(map(tuple, a.reshape(-1, 2).tolist()))
    return set(int(v) for a in arrs for v in np.asarray(a).reshape(-1)), pairs


def test_zk_nothing_unmasked_in_the_proof():
    S = 4242
    w, c, x = _zk_inst(S, seed=21)
    bit, proof, claim, opening, acts = _zk_run(w, c, x)
    _zk_check(w, c, bit, proof, opening, acts)
    sh = sp._ZKShape(len(w), 1, c, 8)
    singles, pairs = _field_elements(proof, opening)
    # the evaluation of x at the sumcheck point, and at every prefix-compatible point
    xr = sp._t(to_np(mle_eval(pad_pow2(from_int(x), axis=0), claim.point[:sh.md], base=True)))
    assert xr not in pairs and xr != sp._t(proof.y)
    # the evaluation of the committed bits at the sumcheck point
    m_bits = np.zeros(sh.nb, dtype=np.uint64)
    m_bits[:sh.kbits] = [(S >> j) & 1 for j in range(sh.kbits)]
    br = sp._t(to_np(mle_eval(m_bits, claim.point[:sh.mb], base=True)))
    assert br not in pairs and br != sp._t(proof.yb)
    # the score, <w, x>, the shifted score, as field elements, alone or as an E constant
    for v in (S, S - c, S + (1 << sh.kbits), -S, c - S):
        assert v % P not in singles and (v % P, 0) not in pairs, v
    # no activation and no activation-weighted partial sum we can name appears either
    wx = (w.astype(np.int64) * x)
    for v in (int(wx[::2].sum()), int(wx[1::2].sum()), int(x.sum())):
        assert v % P not in singles
    # contrast: in the transparent mode (b) the first round message sums to <w, x>
    zt, pt, _ = prove_bit(w, c, x, Transcript(b"t"))
    assert sp._t(sp.e_add(pt.rounds[0, 0], pt.rounds[0, 1])) == ((S - c) % P, 0)
    # in mode (c) it sums to C + rho Q with C a function of (c, bit) only: recompute rho
    # from the transcript and compare
    params = PCSParams()
    tv = Transcript(b"zk")
    MaskedActivations.for_verifier(acts.root, 1, len(w)).bind(tv)
    sp._zk_absorb_statement(tv, sh, sp._check_w(w), c, 8, params, CTX, (bit,), sp.ZK_POLY_ID)
    tv.absorb("zkbit/com_b", sp._zk_com(proof.root_b, sh.nB, params).to_bytes())
    tv.absorb("zkbit/com_q", sp._zk_com(proof.root_q, sh.mq, params, m1=1).to_bytes())
    tv.absorb("zkbit/Q", proof.Q)
    tv.challenge_ext_vec(sh.mt), tv.challenge_ext_vec(sh.mb + sh.mt), tv.challenge_ext(), tv.challenge_ext()
    rho = sp._t(tv.challenge_ext())
    C = ((-c - (1 - bit) * (1 << sh.kbits)) % P, 0)
    h0 = _ea(sp._t(proof.rounds3[0, 0]), sp._t(proof.rounds3[0, 1]))
    assert h0 == _ea(C, _em(rho, sp._t(proof.Q)))
    # proofs of the same statement share no revealed value
    bit2, proof2, claim2, opening2, acts2 = _zk_run(w, c, x)
    s2, p2 = _field_elements(proof2, opening2)
    assert not (pairs & p2) and proof.root_b != proof2.root_b and proof.root_q != proof2.root_q
    assert len(singles & s2) <= 2          # only trivial values (0, 1) may coincide
    assert proof.size_bytes == proof2.size_bytes           # the size does not depend on the witness
    w3, c3, x3 = _zk_inst(-S, seed=23)
    assert _zk_run(w3, c3, x3)[1].size_bytes == proof.size_bytes


def _solve_mod_p(mat, rhs):
    """Solve mat * x = rhs over F_p (small dense system, python ints)."""
    n = len(mat)
    a = [list(r) + [b] for r, b in zip(mat, rhs)]
    for i in range(n):
        piv = next(r for r in range(i, n) if a[r][i] % P)
        a[i], a[piv] = a[piv], a[i]
        inv = pow(a[i][i], P - 2, P)
        a[i] = [v * inv % P for v in a[i]]
        for r in range(n):
            if r != i and a[r][i]:
                f = a[r][i]
                a[r] = [(v - f * u) % P for v, u in zip(a[r], a[i])]
    return [a[i][n] for i in range(n)]


def _two_cell_mask(size, point, target):
    """Base-field table with two non-zero cells whose MLE at ``point`` (E) is ``target``."""
    e0, e1 = sp._ONE, sp._ONE
    for k, r in enumerate(point):
        r = sp._t(r)
        e0 = _em(e0, _es(sp._ONE, r))
        e1 = _em(e1, r if k == 0 else _es(sp._ONE, r))
    a0, a1 = _solve_mod_p([[e0[0], e1[0]], [e0[1], e1[1]]], list(target))
    out = np.zeros(size, dtype=np.uint64)
    out[0], out[1] = a0, a1
    return out


def test_zk_sumcheck_view_simulated_without_witness_and_explained_by_any_witness():
    """Honest-verifier simulation of the sumcheck layer (everything except the
    two PCS openings).  A view (Q, round messages, y, yb, q(r)) is drawn from
    the PUBLIC statement alone, for challenges fixed in advance.  Then, for
    two different activation tables with the same bits, we exhibit prover
    randomness (the mask polynomial q and the mask values) under which the
    HONEST prover code outputs exactly that view.  The map randomness -> view
    is a bijection for every witness, so real and simulated views are
    identically distributed, whatever the activations."""
    shapes = set()
    for d, T in ((24, 3), (200, 1), (3, 1), (5, 3), (2, 1)):
        sh = _simulate_and_explain(d, T, np.random.default_rng(31 + d + T))
        shapes.add((sh.nA > sh.nB) - (sh.nA < sh.nB))
    assert shapes == {-1, 0, 1}                # activation part shorter, equal, longer than the bit part


def _simulate_and_explain(d, T, rng):
    w = rng.integers(-127, 128, d).astype(np.int8)
    X1 = rng.integers(-128, 128, (T, d)).astype(np.int64)
    c = -int(np.median(X1 @ w.astype(np.int64)))
    zbits = zk_bits(w, c, X1)
    X2 = X1
    while np.array_equal(X2, X1) or zk_bits(w, c, X2) != zbits:
        X2 = rng.integers(-128, 128, (T, d)).astype(np.int64)
    sh = sp._ZKShape(d, T, c, 8)
    wh = sp._check_w(w)
    wf = pad_pow2(from_int(wh.astype(np.int64)), axis=0)
    rand_e = lambda: sp._t(sp._zk._rand_field((2,)))
    # the verifier's coins
    sigma, tau = sp._zk._rand_field((sh.mt, 2)), sp._zk._rand_field((sh.mb + sh.mt, 2))
    alpha, beta, rho = rand_e(), rand_e(), rand_e()
    rs = sp._zk._rand_field((sh.n, 2))
    omega = sp._zk_omega(sh, sigma)
    C = sp._zk_claim(sh, omega, c, zbits)
    # ---- SIMULATOR (uses w, c, zbits only)
    Q = rand_e()
    claim = _ea(C, _em(rho, Q))
    view = []
    for j in range(sh.n):
        h = [rand_e() for _ in range(sh.deg(j) + 1)]
        h[1] = _es(claim, h[0])
        view.append(h)
        claim = sp._interp_nodes(h, sp._t(rs[j]))
    y, yb = rand_e(), rand_e()
    rhs, _ = sp._zk_final(sh, wf, omega, tau, alpha, beta, rs, _aa(y), _aa(yb))
    qr = _em(_es(claim, rhs), _einv(rho))
    # the verifier's algebraic checks hold for the simulated view
    chk = _ea(C, _em(rho, Q))
    for j, h in enumerate(view):
        assert _ea(h[0], h[1]) == chk
        chk = sp._interp_nodes(h, sp._t(rs[j]))
    assert chk == _ea(rhs, _em(rho, qr))
    # ---- EXPLANATION by each witness
    for X in (X1, X2):
        scores = [int(v) + c for v in X @ w.astype(np.int64)]
        bits = np.zeros((sh.Tp, sh.nb), dtype=np.uint64)
        for t, s_ in enumerate(scores):
            m = s_ + (1 - zbits[t]) * (1 << sh.kbits)
            assert 0 <= m < 1 << sh.kbits
            bits[t, :sh.kbits] = [(m >> j) & 1 for j in range(sh.kbits)]
        # mask halves hitting the simulated y and yb
        pa, pb = rs[:sh.nA - 1], rs[:sh.nB - 1]
        x_half = pad_pow2(pad_pow2(from_int(X), axis=1), axis=0).reshape(-1)
        re_, reb = sp._t(rs[sh.nA - 1]), sp._t(rs[sh.nB - 1])
        xr = sp._t(to_np(mle_eval(x_half, pa, base=True)))
        br = sp._t(to_np(mle_eval(bits.reshape(-1), pb, base=True)))
        r_a = _two_cell_mask(x_half.shape[0], pa, _em(_es(y, _em(_es(sp._ONE, re_), xr)), _einv(re_)))
        r_b = _two_cell_mask(bits.size, pb, _em(_es(yb, _em(_es(sp._ONE, reb), br)), _einv(reb)))

        def run(mask_poly):
            it = iter(rs)
            part_a, part_b, _ = sp._zk_parts(sh, wh, X, r_a, bits, r_b, omega, tau, alpha, beta)
            msgs, rs2, last = sp._zk_rounds(sh, part_a, part_b, mask_poly, rho,
                                            _ea(C, _em(rho, Q)), lambda msg: next(it))
            return msgs, part_a.y, part_b.yb, last
        plain, y0, yb0, last0 = run(None)
        assert y0 == y and yb0 == yb
        assert last0 == rhs                            # unmasked sumcheck of a true statement
        # mask polynomial: round j of the view minus the unmasked round = rho 2^(n-j-1) (const + q_j(z))
        coef, tot = [], (0, 0)
        for j in range(sh.n):
            D = sh.deg(j)
            sc_inv = _em(_einv(rho), (pow(pow(2, sh.n - j - 1, P), P - 2, P), 0))
            vals = [_em(_es(view[j][z_], sp._t(plain[j][z_])), sc_inv) for z_ in range(D + 1)]
            vand = [[pow(z_, e, P) for e in range(D + 1)] for z_ in range(D + 1)]
            sol = [_solve_mod_p(vand, [v[k] for v in vals]) for k in (0, 1)]
            cj = [(sol[0][e], sol[1][e]) for e in range(1, D + 1)]
            coef.append(cj)
            for a_ in cj:
                tot = _ea(tot, a_)
        q0 = _esc(_es(Q, _esc(tot, pow(2, sh.n - 1, P))), pow(pow(2, sh.n, P), P - 2, P))
        mask_poly = sp._MaskPoly(sh, q0, coef)
        assert mask_poly.hypercube_sum() == Q
        msgs, y1, yb1, last1 = run(mask_poly)
        for j in range(sh.n):
            assert [sp._t(v) for v in msgs[j]] == view[j], j
        assert y1 == y and yb1 == yb and mask_poly.pre == qr
        assert last1 == _ea(rhs, _em(rho, qr))
    return sh


def test_zk_committed_wrappers():
    rng = np.random.default_rng(41)
    for d, T in ((200, 1), (48, 4)):
        w = rng.integers(-127, 128, d).astype(np.int8)
        X = rng.integers(-128, 128, (T, d)).astype(np.int64)
        c = -int(np.median(X @ w.astype(np.int64))) if T > 1 else 17
        bits, cp = prove_bit_zk_committed(w, c, X[0] if T == 1 else X, Transcript(b"e2e"), CTX)
        assert (bits if T > 1 else (bits,)) == zk_bits(w, c, X)
        root = verify_bit_zk_committed(w, c, bits, cp, Transcript(b"e2e"), CTX, T=T)
        assert root == cp.root_x and cp.size_bytes > cp.proof.size_bytes
        assert _rejects(lambda: verify_bit_zk_committed(w, c, bits, cp, Transcript(b"e2e"), CTX + b"x", T=T))
        assert _rejects(lambda: verify_bit_zk_committed(
            w, c, bits, dataclasses.replace(cp, root_x=bytes(32)), Transcript(b"e2e"), CTX, T=T))
        assert _rejects(lambda: verify_bit_zk_committed(w, c, bits, None, Transcript(b"e2e"), CTX, T=T))
        flip = (1 - bits) if T == 1 else (1 - bits[0],) + bits[1:]
        assert _rejects(lambda: verify_bit_zk_committed(w, c, flip, cp, Transcript(b"e2e"), CTX, T=T))


def test_zk_limit_activation_range_is_a_precondition():
    """NOT a soundness test: this documents the one thing the bit proof takes
    from outside.  If the table behind the claim is NOT made of 8-bit integers
    (here one activation of about 2^57), the integer score is p - 5 > 0 but
    every field relation holds for the score -5, and the bit 0 is accepted.
    The proof of inference (or a range proof on the committed table) must
    exclude such tables; MaskedActivations does not."""
    d = 16
    rng = np.random.default_rng(51)
    w = rng.integers(-127, 128, d).astype(np.int8)
    w[0], w[1] = 127, 1
    x = rng.integers(-128, 128, d).astype(np.int64)
    rest = int(np.dot(w[2:].astype(np.int64), x[2:]))
    target = P - 5 - rest
    x[1] = target % 127
    x[0] = (target - int(x[1])) // 127
    assert sum(int(a) * int(b) for a, b in zip(w, x)) == P - 5 and int(x[0]) > 1 << 56
    try:
        _zk_run(w, 0, x)
        raise AssertionError("the honest prover must refuse out-of-range activations")
    except ValueError:
        pass
    bit, proof, claim, opening, acts = _zk_run(w, 0, x, cheat=dict(skip_range=True, scores=[-5]))
    assert bit == 0
    _zk_check(w, 0, bit, proof, opening, acts)             # accepted: wrong bit for the integer score


def test_gpu_bit_modes():
    """Kernel provers (skipped without cupy and a CUDA device): transparent
    bit proof byte-identical to the numpy prover; zero-knowledge proofs from
    the kernel prover accepted by the numpy verifier."""
    try:
        from zkprobe import gpu
        ok, why = gpu.gpu_available()
    except Exception as exc:                               # pragma: no cover
        ok, why = False, repr(exc)
    if not ok:
        print("   (skipped: %s)" % why)
        return
    import cupy as cp
    rng = np.random.default_rng(61)
    for d in (3584, 4096):
        w = rng.integers(-127, 128, d).astype(np.int8)
        x = rng.integers(-128, 128, d).astype(np.int64)
        c = -int(np.dot(w.astype(np.int64), x)) - 3
        z, p_cpu, e_cpu = prove_bit(w, c, x, Transcript(b"t"))
        z2, p_gpu, e_gpu = prove_bit(w, c, cp.asarray(x), Transcript(b"t"), sumcheck=gpu._sumcheck_k)
        assert z == z2 == 0 and p_cpu.to_bytes() == p_gpu.to_bytes() and e_cpu.to_bytes() == e_gpu.to_bytes()
        acts = MaskedActivations.commit(x)
        tp = Transcript(b"zk"); acts.bind(tp)
        bit, proof, claim = prove_bit_zk(w, c, cp.asarray(x), cp.asarray(acts.mask), tp, CTX)
        opening = acts.discharge(claim, tp)
        assert bit == 0
        _zk_check(w, c, bit, proof, opening, acts)
        assert _rejects(lambda: _zk_check(w, c, 1, proof, opening, acts))
    d, T = 384, 16
    w = rng.integers(-127, 128, d).astype(np.int8)
    X = rng.integers(-128, 128, (T, d)).astype(np.int64)
    c = -int(np.median(X @ w.astype(np.int64)))
    acts = MaskedActivations.commit(X)
    tp = Transcript(b"zk"); acts.bind(tp)
    bits, proof, claim = prove_bit_zk(w, c, cp.asarray(X), cp.asarray(acts.mask), tp, CTX)
    assert bits == zk_bits(w, c, X)
    _zk_check(w, c, bits, proof, acts.discharge(claim, tp), acts, T=T)



# =============================================================================
# regression tests for the re-review of 15 December (evening)
# =============================================================================
class _LyingList(list):
    """len() says n, iteration yields nothing: `len(paths) == n` passes and
    `zip(idx, cols, paths)` checks no Merkle path (the review's FakePaths)."""

    def __init__(self, n):
        super().__init__()
        self._n = n

    def __len__(self):
        return self._n


class _IntLike(int):
    """An int subclass that compares equal to anything."""

    def __eq__(self, other):
        return True

    __hash__ = int.__hash__


class _Arr(np.ndarray):
    pass


def test_canonical_proof_objects_only():
    """Review finding: with a list subclass for the Merkle paths the PCS
    verifiers checked no path at all, and verify_bit accepted z = 1 for a
    score of -1000; the same object got past MaskedActivations.verify.  Every
    verifier of this module now rebuilds the prover's objects from exact
    builtin types first (zkprobe/canon.py) and refuses anything else."""
    import types
    w, c, x = _inst()
    # ---- score mode
    s, proof, _ = prove_score(w, c, x, Transcript(b"t"))
    verify_score(w, c, s, proof, Transcript(b"t"))
    for bad in (dataclasses.replace(proof, rounds=proof.rounds.view(_Arr)),
                dataclasses.replace(proof, rounds=proof.rounds.astype(object)),
                dataclasses.replace(proof, y=proof.y.tolist()),
                types.SimpleNamespace(rounds=proof.rounds, y=proof.y, pool=None),
                dataclasses.replace(proof, pool=types.SimpleNamespace(rounds=proof.rounds, y=proof.y)),
                None):
        assert _rejects(lambda: verify_score(w, c, s, bad, Transcript(b"t")))
    assert _rejects(lambda: verify_score(w, c, _IntLike(s), proof, Transcript(b"t")))
    # ---- transparent bit mode
    z, bp, _ = prove_bit(w, c, x, Transcript(b"t"))
    verify_bit(w, c, z, bp, Transcript(b"t"))
    n_open = len(bp.opening.paths)
    for bad_op in (dataclasses.replace(bp.opening, paths=_LyingList(n_open)),
                   dataclasses.replace(bp.opening, paths=tuple(bp.opening.paths)[:-1]),
                   dataclasses.replace(bp.opening, columns=bp.opening.columns.view(_Arr)),
                   types.SimpleNamespace(u=bp.opening.u, u_prox=bp.opening.u_prox,
                                         columns=bp.opening.columns, paths=bp.opening.paths)):
        assert _rejects(lambda: verify_bit(w, c, z, dataclasses.replace(bp, opening=bad_op), Transcript(b"t")))
    com = bp.com
    fake_com = type(com)(com.root, com.m, com.m1, com.m2, com.blowup, _IntLike(0))
    assert _rejects(lambda: verify_bit(w, c, z, dataclasses.replace(bp, com=fake_com), Transcript(b"t")))
    assert _rejects(lambda: verify_bit(w, c, _IntLike(z), bp, Transcript(b"t")))
    # ---- zero-knowledge bit mode
    w, c, x = _zk_inst(-1000, seed=71)
    bit, proof, claim, opening, acts = _zk_run(w, c, x)
    _zk_check(w, c, bit, proof, opening, acts)
    for which in ("open_b", "open_q"):
        op = getattr(proof, which)
        for name, val in (("paths", _LyingList(len(op.paths))), ("salts", _LyingList(len(op.salts))),
                          ("paths", [_LyingList(len(q)) for q in op.paths]),
                          ("columns", op.columns.view(_Arr)), ("s", op.s.astype(object))):
            p2 = dataclasses.replace(proof, **{which: dataclasses.replace(op, **{name: val})})
            assert _rejects(lambda: _zk_check(w, c, bit, p2, opening, acts)), (which, name)
        ns = types.SimpleNamespace(**{f.name: getattr(op, f.name) for f in dataclasses.fields(op)})
        assert _rejects(lambda: _zk_check(w, c, bit, dataclasses.replace(proof, **{which: ns}), opening, acts))
    ns = types.SimpleNamespace(**{f.name: getattr(proof, f.name) for f in dataclasses.fields(proof)})
    assert _rejects(lambda: _zk_check(w, c, bit, ns, opening, acts))
    assert _rejects(lambda: _zk_check(w, c, _IntLike(bit), proof, opening, acts))
    assert _rejects(lambda: _zk_check(w, c, _LyingList(1), proof, opening, acts))
    assert _rejects(lambda: _zk_check(w, c, bit, dataclasses.replace(proof, rounds3=proof.rounds3.view(_Arr)),
                                      opening, acts))
    # the discharge of the claim on the masked activations
    for name, val in (("paths", _LyingList(len(opening.paths))), ("salts", _LyingList(len(opening.salts))),
                      ("u_star", opening.u_star.view(_Arr))):
        assert _rejects(lambda: _zk_check(w, c, bit, proof, dataclasses.replace(opening, **{name: val}), acts)), name
    # the review's substitution: an honest opening of ANOTHER table, presented against
    # the commitment with a path list that iterates as empty
    from zkprobe.claims import EvalClaim
    X0, X1 = x, np.roll(x, 1)
    a0, a1 = MaskedActivations.commit(X0), MaskedActivations.commit(X1)
    a1._state.commitment = a0.commitment
    point = Transcript(b"pt").challenge_ext_vec(a0.commitment.m)
    value1, op1 = sp._zk.open(a1._state, np.asarray(point), Transcript(b"sub"))
    fake = EvalClaim(sp.ZK_POLY_ID, np.asarray(point), np.asarray(value1, dtype=np.uint64))
    ver = MaskedActivations.for_verifier(a0.root, 1, len(w))
    for paths in (_LyingList(len(op1.paths)), op1.paths):
        assert _rejects(lambda: ver.verify(fake, dataclasses.replace(op1, paths=paths), Transcript(b"sub")))
    # committed wrapper
    bits, cp = prove_bit_zk_committed(w, c, x, Transcript(b"e2e"), CTX)
    verify_bit_zk_committed(w, c, bits, cp, Transcript(b"e2e"), CTX)
    bad_open = dataclasses.replace(cp.open_x, paths=_LyingList(len(cp.open_x.paths)))
    assert _rejects(lambda: verify_bit_zk_committed(w, c, bits, dataclasses.replace(cp, open_x=bad_open),
                                                    Transcript(b"e2e"), CTX))
    ns = types.SimpleNamespace(root_x=cp.root_x, proof=cp.proof, open_x=cp.open_x)
    assert _rejects(lambda: verify_bit_zk_committed(w, c, bits, ns, Transcript(b"e2e"), CTX))


def test_weight_range_without_abs_overflow():
    """Review finding: abs(-2^63) overflows, so a weight of -2^63 passed _check_w."""
    w, c, x = _inst()
    s, proof, _ = prove_score(w, c, x, Transcript(b"t"))
    z, bp, _ = prove_bit(w, c, x, Transcript(b"t"))
    bit, zp, claim, opening, acts = _zk_run(w, c, x)
    for v in (-(1 << 63), -129, 129, (1 << 63) - 1):
        wb = w.astype(np.int64)
        wb[0] = v
        assert _rejects(lambda: sp._check_w(wb)), v
        assert _rejects(lambda: verify_score(wb, c, s, proof, Transcript(b"t")))
        assert _rejects(lambda: verify_bit(wb, c, z, bp, Transcript(b"t")))
        assert _rejects(lambda: _zk_check(wb, c, bit, zp, opening, acts))
    for v in (-128, 128):                                    # the ends of the allowed range
        wb = w.astype(np.int64)
        wb[0] = v
        sp._check_w(wb)
    for wb in (np.zeros(0, dtype=np.int8), w.astype(np.float64), w.astype(np.uint8), w.reshape(2, -1)):
        assert _rejects(lambda: sp._check_w(wb))


def test_bit_mode_checks_the_integer_bound():
    """Review finding: verify_bit had no activation-width or token bound.  The
    integer argument needs score_bound(d, c, tokens, act_bits) + 2^k < p."""
    w, c, x = _inst()
    z, bp, _ = prove_bit(w, c, x, Transcript(b"t"))
    verify_bit(w, c, z, bp, Transcript(b"t"))
    # act_bits is part of the header (review finding A4): both sides must use the same
    z16, bp16, _ = prove_bit(w, c, x, Transcript(b"t"), act_bits=16)
    verify_bit(w, c, z16, bp16, Transcript(b"t"), act_bits=16)
    assert _rejects(lambda: verify_bit(w, c, z, bp, Transcript(b"t"), act_bits=16))
    for ab in (0, 33, 64, True, 8.0):
        assert _rejects(lambda: verify_bit(w, c, z, bp, Transcript(b"t"), act_bits=ab)), ab
    # bounds that leave the field: rejected whatever the proof says
    assert _rejects(lambda: sp.score_bound(1 << 20, 0, 1 << 12, 32))
    wide = np.zeros(1 << 16, dtype=np.int8)
    assert _rejects(lambda: verify_bit(wide, 0, z, bp, Transcript(b"t"), T=1 << 16, act_bits=32))
    assert _rejects(lambda: verify_bit(w, c, z, bp, Transcript(b"t"), k=63))
    assert _rejects(lambda: verify_bit(w, sp.C_MAX + 1, z, bp, Transcript(b"t")))
    assert sp.score_bound(1 << 24, sp.C_MAX, 1, 8) + (1 << 62) < P
    # zero-knowledge mode: the same bound fixes the number of committed bits
    for d, cc, ab in ((4096, 0, 8), (3584, -12345, 8), (1 << 24, sp.C_MAX, 8), (64, 0, 32)):
        sh = sp._ZKShape(d, 1, cc, ab)
        assert sh.bound == sp.score_bound(d, cc, 1, ab) < (1 << sh.kbits) <= 2 * sh.bound + 1
        assert sh.kbits <= 62 and (1 << (sh.kbits + 1)) < P
    assert _rejects(lambda: sp._ZKShape(1 << 24, 1, 0, 32))
    assert _rejects(lambda: sp._ZKShape(4096, 1, 0, 33))


def test_composition_with_bound_activations():
    """Review finding: no test bound x or discharged the returned claim.
    Score mode and transparent bit mode, end to end, in the order of
    probe.verify_run: bind the activations, run the probe proof, discharge
    the claim against the binding, with the 8-bit range enforced by the
    verifier-side discharger.  (The zero-knowledge mode does the same with
    MaskedActivations in every test_zk_* above.)"""
    from zkprobe.inference_stub import TransparentActivations
    rng = np.random.default_rng(81)
    d, T, nt = 96, 8, 5
    w = rng.integers(-127, 128, d).astype(np.int8)
    c = 7
    for pooled in (False, True):
        Xa = rng.integers(-127, 128, (T, d) if pooled else (d,)).astype(np.int64)
        Xb = Xa.copy()
        Xb[(0, 7) if pooled else 7] += 1 if Xb[(0, 7) if pooled else 7] < 127 else -1
        shape = (T, d) if pooled else (d,)
        for mode in ("score", "bit"):
            def bob(bound, used, declare_bits=8):
                acts = TransparentActivations(bound, bits=declare_bits)
                tp = Transcript(b"comp")
                acts.bind(tp)
                prove = prove_score if mode == "score" else prove_bit
                if pooled:
                    out, proof, ec = prove(w, c, None, tp, X=used, n_tokens=nt)
                else:
                    out, proof, ec = prove(w, c, used, tp)
                return out, proof, acts.commitment, acts.discharge(ec)

            def alice(out, proof, commitment, opening, check_discharge=True):
                # verifier-side object from the 32-byte binding and HER shape and bit width
                # (for_verifier wants the LWE run's ProbeContext, which this baseline has not)
                av = TransparentActivations(commitment=commitment, shape=shape, bits=8)
                tv = Transcript(b"comp")
                av.bind(tv)
                kw = dict(T=T, n_tokens=nt) if pooled else {}
                verify = verify_score if mode == "score" else verify_bit
                ec = verify(w, c, out, proof, tv, **kw)
                if check_discharge:
                    av.verify(ec, opening)
                return ec
            out, proof, com, op = bob(Xa, Xa)
            ref = plain_score(w, c, Xa[:nt].sum(0) if pooled else Xa)
            assert out == (ref if mode == "score" else (1 if ref >= 0 else 0))
            alice(out, proof, com, op)
            # Bob binds Xa and proves the probe on Xb: the probe proof alone verifies,
            # the discharge against the binding refuses it
            out2, proof2, com2, op2 = bob(Xa, Xb)
            alice(out2, proof2, com2, op2, check_discharge=False)
            assert _rejects(lambda: alice(out2, proof2, com2, op2))
            # a proof made under another binding does not verify under this one
            out3, proof3, com3, op3 = bob(Xb, Xb)
            assert _rejects(lambda: alice(out3, proof3, com, op))
            # bound activations outside the signed 8-bit range: refused at the discharge
            Xbig = Xa.copy()
            Xbig[(0, 0) if pooled else 0] = 300
            out4, proof4, com4, op4 = bob(Xbig, Xbig, declare_bits=None)
            assert _rejects(lambda: alice(out4, proof4, com4, op4))


def test_review_a3_unpadded_rows_round_trip():
    """Review finding A3: a 3-row tensor proven as is, verified with the padded count
    T = 4 and the actual prefix n_tokens = 3 (the header absorbs both separately)."""
    w = np.array([1, 1], dtype=np.int64)
    X = np.ones((3, 2), dtype=np.int64)
    s, proof, _ = prove_score(w, 0, None, Transcript(b"a3"), X=X)
    assert s == 6
    verify_score(w, 0, s, proof, Transcript(b"a3"), T=4, n_tokens=3)
    assert _rejects(lambda: verify_score(w, 0, s, proof, Transcript(b"a3"), T=4))      # prefix 4
    z, bp, _ = prove_bit(w, 0, None, Transcript(b"a3"), X=X)
    verify_bit(w, 0, z, bp, Transcript(b"a3"), T=4, n_tokens=3)
    assert _rejects(lambda: verify_bit(w, 0, z, bp, Transcript(b"a3"), T=4, n_tokens=2))


def test_review_a3_bit_mode_needs_two_features():
    w1, x1 = np.array([3], dtype=np.int64), np.array([2], dtype=np.int64)
    try:
        prove_bit(w1, 0, x1, Transcript(b"d1"))
        raise AssertionError("d = 1 accepted by the transparent bit prover")
    except ValueError:
        pass
    w2, x2 = np.array([3, 0], dtype=np.int64), np.array([2, 0], dtype=np.int64)
    z, bp, _ = prove_bit(w2, 0, x2, Transcript(b"d1"))              # the documented workaround
    verify_bit(w2, 0, z, bp, Transcript(b"d1"))


def test_review_a4_header_binds_label_and_width():
    """Review finding A4: poly_id and act_bits are in the header before any challenge."""
    w, c, x = _inst()
    s, proof, _ = prove_score(w, c, x, Transcript(b"a4"), poly_id="layer7")
    verify_score(w, c, s, proof, Transcript(b"a4"), poly_id="layer7")
    assert _rejects(lambda: verify_score(w, c, s, proof, Transcript(b"a4"), poly_id="layer8"))
    z, bp, _ = prove_bit(w, c, x, Transcript(b"a4"), poly_id="layer7")
    verify_bit(w, c, z, bp, Transcript(b"a4"), poly_id="layer7")
    assert _rejects(lambda: verify_bit(w, c, z, bp, Transcript(b"a4")))
    bit, zp_, claim, opening, acts = _zk_run(w, c, x)
    _zk_check(w, c, bit, zp_, opening, acts)


def test_review_b6_masked_activations_bind_once():
    """Review finding B6: a prover-side MaskedActivations (one mask R) serves one proof."""
    w, c, x = _inst()
    acts = MaskedActivations.commit(x)
    acts.bind(Transcript(b"b6"))
    try:
        acts.bind(Transcript(b"b6"))
        raise AssertionError("mask bound twice")
    except RuntimeError:
        pass


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v()
            print("ok", k)
