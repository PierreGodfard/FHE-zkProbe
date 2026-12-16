"""Tests for zkprobe/deferred/session.py: Phase 1 with Bob's proof, Alice's
verification, and Phase 2, through the two parties' entry points.

    PYTHONPATH=. python3 tests/test_deferred_e2e.py          (numpy, toy sizes, about 10 s;
                                                              one more test with a CUDA device)

Toy key (n = 32, d = 64, the real 129 slots) and 24 PCS queries: the sizes are
for speed, not for security.  The stand-in for the proof of inference is the
hiding commitment to [x | mask] (session.CommittedStandIn) unless a test says
otherwise.  Bob's session verifies Alice's key proof (keyproof.py) in every
test; two toy keys are shared by all tests so that only two key proofs are made.
"""
import copy
import inspect
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from zkprobe.errors import VerificationError                       # noqa: E402
from zkprobe.field import P                                        # noqa: E402
from zkprobe.deferred import keyproof as kp                        # noqa: E402
from zkprobe.deferred import keys as K                             # noqa: E402
from zkprobe.deferred import proof as dp                           # noqa: E402
from zkprobe.deferred import protocol as PR                        # noqa: E402
from zkprobe.deferred import session as S                          # noqa: E402

U64 = np.uint64
DELTA = K.DELTA
D_TOY = 64
TQ = 24
KPP = kp.KeyProofParams(queries=TQ)             # Alice's key proof at test size
REFUSED = (PR.ProtocolError, VerificationError)
_KEYS = {}


def toy_key(key_seed=1):
    """(w, sk, pk, key proof) of a toy key, made once per key_seed."""
    if key_seed not in _KEYS:
        rng = np.random.default_rng(9000 + key_seed)
        prm = K.preset("toy")
        w = rng.integers(-127, 128, size=D_TOY)
        sk, pk = K.keygen(w, prm, rng, seed=bytes([key_seed]) * 32)
        _KEYS[key_seed] = (w, sk, pk, kp.prove_key(sk, pk, w, params=KPP))
    return _KEYS[key_seed]


def standin(name):
    return {"committed": lambda: S.CommittedStandIn(queries=TQ), "transparent": S.TransparentStandIn,
            "revealed": S.RevealedTableStandIn}[name]()


class World:
    """Alice and Bob with a toy key."""

    def __init__(self, seed=1, kind="committed", proof_batch=4, model="toy-model", layer="L20",
                 bob_model=None, bob_layer=None, bob_queries=TQ, bob_batch=None, key_seed=1):
        self.rng = rng = np.random.default_rng(seed)
        self.prm = K.preset("toy")
        self.w, self.sk, self.pk, self.key_proof = toy_key(key_seed)
        st = standin(kind)
        self.pp = dp.DeferredParams(queries=TQ, mask_x=st.mask_x)
        self.alice = S.AliceSession(self.sk, self.pk, model, layer, proof_params=self.pp,
                                    proof_batch=proof_batch, standin=st, rng=rng)
        self.bob = S.BobSession(self.alice.public_key, self.key_proof, self.prm, bob_model or model,
                                bob_layer or layer,
                                proof_params=dp.DeferredParams(queries=bob_queries, mask_x=st.mask_x),
                                proof_batch=bob_batch or proof_batch, standin=standin(kind), rng=rng,
                                self_check=True, key_proof_params=KPP)
        self.nonce = self.alice.new_nonce()

    def data(self, T):
        X = self.rng.integers(-128, 128, size=(T, D_TOY))
        return X, X @ self.w

    def honest(self, X, sizes=None, nonce=None):
        return self.bob.phase1(X, self.nonce if nonce is None else nonce, sizes)

    def raw(self, X, sizes=None):
        """Ciphertexts and witness without a proof (what a cheating Bob starts from)."""
        return self.bob.bob.phase1(X, sizes)

    def prove(self, a, b, wit, sizes=None, nonce=None, first=0, **kw):
        """Bob's prover on explicit ciphertexts / witness (cheating-prover tests)."""
        return self.bob._prove(a, b, wit, self.nonce if nonce is None else nonce, first, sizes, **kw)

    def finish(self, handle, thr):
        msg = self.alice.garble(handle, thr)
        return self.alice.decode(msg, self.bob.evaluate(msg)), msg

    def untouched(self):
        a = self.alice
        return not a._verified and not a._seen and not a._pending and all(not v for v in a._nonces.values())


class TestHonest(unittest.TestCase):
    def test_single_score(self):
        wd = World(1, proof_batch=1)
        X, s = wd.data(2)
        for i, (thr, want) in enumerate(((int(s[0]), 1), (int(s[1]) + 1, 0))):
            sub = wd.honest(X[i:i + 1])
            self.assertEqual((len(sub), len(sub.chunks), sub.first_index), (1, 1, i))
            h = wd.alice.accept(sub)
            self.assertEqual((h.n_scores, h.n_decisions), (1, 1))
            dec, msg = wd.finish(h, thr)
            self.assertEqual(dec.tolist(), [want])
            self.assertEqual(msg.payload_bytes(), 16 + 16 * (64 + 61) + 64)   # two full SHA-256 output commitments

    def test_batch_one_decision_per_score(self):
        wd = World(2, proof_batch=4)
        X, s = wd.data(6)
        thr = s.copy()
        thr[::2] += 1                                   # even: just below the threshold; odd: fires
        stats, vstats = {}, {}
        sub = wd.bob.phase1(X, wd.nonce, stats=stats)
        self.assertEqual([c["Q"] for c in stats["chunks"]], [4, 2])           # the public cut
        self.assertEqual(sub.ciphertext_bytes(), 6 * 8 * (wd.pk.n + K.SLOTS))
        self.assertEqual(sub.proof_bytes(), sum(c["proof_bytes"] for c in stats["chunks"]))
        h = wd.alice.accept(sub, stats=vstats)
        self.assertEqual([c["Q"] for c in vstats["chunks"]], [4, 2])
        self.assertEqual(len(wd.alice.claims(h)), 6)                         # one activation claim per score
        dec, msg = wd.finish(h, thr)
        self.assertEqual(dec.tolist(), PR.plain_decisions(s, thr).tolist())
        self.assertEqual(dec.tolist(), [0, 1, 0, 1, 0, 1])

    def test_any_token_decisions(self):
        wd = World(3, proof_batch=4)                    # decisions span proofs: 11 scores = 4 + 4 + 3
        sizes = np.array([1, 4, 6])
        X, s = wd.data(11)
        # decision 0 fires by equality, decision 1 misses by one, decision 2: exactly one token fires
        thr = np.repeat([s[0], s[1:5].max() + 1, s[5:].max()], sizes)
        sub = wd.honest(X, sizes)
        h = wd.alice.accept(sub)
        self.assertEqual((h.n_scores, h.n_decisions), (11, 3))
        msg = wd.alice.garble(h, thr)
        self.assertEqual(msg.sizes.tolist(), [1, 4, 6])                      # the layout Bob declared and proved
        reply = wd.bob.evaluate(msg)
        self.assertEqual(reply.labels.shape, (3, 2))                         # one label per decision
        dec = wd.alice.decode(msg, reply)
        self.assertEqual(dec.tolist(), [1, 0, 1])
        self.assertEqual(dec.tolist(), PR.plain_decisions(s, thr, sizes).tolist())

    def test_two_submissions_one_garbling(self):
        wd = World(4, proof_batch=4)
        X, s = wd.data(7)
        sub1 = wd.honest(X[:3], np.array([3]))
        sub2 = wd.honest(X[3:])
        self.assertEqual((sub1.first_index, sub2.first_index), (0, 3))       # indices run on under the nonce
        h2 = wd.alice.accept(sub2)                      # any order of acceptance
        h1 = wd.alice.accept(sub1)
        thr = np.concatenate([np.full(3, s[:3].max() + 1), s[3:]])
        msg = wd.alice.garble([h1, h2], thr)
        dec = wd.alice.decode(msg, wd.bob.evaluate(msg))
        self.assertEqual(dec.tolist(), [0, 1, 1, 1, 1])

    def test_other_standins(self):
        for kind in ("transparent", "revealed"):
            wd = World(5, kind=kind, proof_batch=2)
            X, s = wd.data(3)
            thr = s + np.array([0, 1, 0])
            dec, _ = wd.finish(wd.alice.accept(wd.honest(X)), thr)
            self.assertEqual(dec.tolist(), [1, 0, 1], kind)

    def test_context_encoding(self):
        base = dict(pk_digest=bytes(32), model_id="m", layer_id="l", nonce=bytes(16), index=5, decision=4,
                    position=1, size=3)
        ref = S.QueryContext(**base).to_bytes()
        for name, other in (("pk_digest", bytes([1]) * 32), ("model_id", "m2"), ("layer_id", "l2"),
                            ("nonce", bytes([1]) * 16), ("index", 6), ("decision", 5), ("position", 2),
                            ("size", 4)):
            self.assertNotEqual(S.QueryContext(**dict(base, **{name: other})).to_bytes(), ref, name)
        # length-prefixed fields: moving a byte from one identifier to the next changes the encoding
        self.assertNotEqual(S.QueryContext(**dict(base, model_id="ml", layer_id="")).to_bytes(),
                            S.QueryContext(**dict(base, model_id="m", layer_id="l")).to_bytes())
        ctxs = S.query_contexts(bytes(32), "m", "l", bytes(16), 7, np.array([2, 3]))
        want = [(7, 7, 0, 2), (8, 7, 1, 2), (9, 9, 0, 3), (10, 9, 1, 3), (11, 9, 2, 3)]
        self.assertEqual(ctxs, [S.QueryContext(bytes(32), "m", "l", bytes(16), *v).to_bytes() for v in want])
        self.assertEqual(len(set(ctxs)), 5)


class TestGarblingNeedsAVerifiedProof(unittest.TestCase):
    def test_garble_takes_a_receipt_and_nothing_else(self):
        wd = World(11)
        self.assertEqual(list(inspect.signature(wd.alice.garble).parameters), ["handles", "thresholds"])
        X, s = wd.data(2)
        sub = wd.honest(X)                              # never shown to accept()
        other = World(11)                               # the SAME keys in another session object
        h_other = other.alice.accept(other.honest(X))
        fake = S.VerifiedBatch(os.urandom(16), 2, 2)
        for bad in (None, sub, fake, h_other, [fake], [], PR.CiphertextBatch(sub.a, sub.b, []), b"x" * 16,
                    True):
            with self.assertRaises(PR.ProtocolError):
                wd.alice.garble(bad, 0)
        self.assertTrue(wd.untouched())
        h = wd.alice.accept(sub)
        with self.assertRaises(PR.ProtocolError):       # a good receipt next to a bad one: nothing is garbled
            wd.alice.garble([h, fake], 0)
        with self.assertRaises(PR.ProtocolError):
            wd.alice.garble([h, h], 0)
        dec, _ = wd.finish(h, s)
        self.assertEqual(dec.tolist(), [1, 1])

    def test_failed_verification_leaves_nothing_to_garble(self):
        wd = World(12)
        X, s = wd.data(5)                               # two proofs: 4 + 1
        sub = wd.honest(X)
        bad = copy.deepcopy(sub)
        bad.a[4, 0] = U64((int(bad.a[4, 0]) + 1) % P)   # one coordinate of the LAST ciphertext
        with self.assertRaises(VerificationError):
            wd.alice.accept(bad)
        self.assertTrue(wd.untouched())                 # all or nothing: the first proof was fine
        with self.assertRaises(VerificationError):
            wd.alice.verify_only(bad)
        self.assertEqual(wd.alice.verify_only(sub), 5)  # a dry run records nothing either
        self.assertTrue(wd.untouched())
        dec, _ = wd.finish(wd.alice.accept(sub), s)     # the honest submission is still acceptable
        self.assertEqual(dec.tolist(), [1] * 5)

    def test_proof_for_other_ciphertexts(self):
        wd = World(13, proof_batch=2)
        X, s = wd.data(4)
        sub1 = wd.honest(X[:2])
        sub2 = wd.honest(X[2:])
        # the proof of submission 1 with the (honest, well-formed) ciphertexts of submission 2
        mixed = copy.deepcopy(sub1)
        mixed.a, mixed.b = sub2.a.copy(), sub2.b.copy()
        with self.assertRaises(VerificationError):
            wd.alice.accept(mixed)
        # ... and at the indices of submission 2
        mixed.first_index = sub2.first_index
        with self.assertRaises(VerificationError):
            wd.alice.accept(mixed)
        # the two ciphertexts of one proof in the other order
        swapped = copy.deepcopy(sub1)
        swapped.a, swapped.b = sub1.a[::-1].copy(), sub1.b[::-1].copy()
        with self.assertRaises(VerificationError):
            wd.alice.accept(swapped)
        self.assertTrue(wd.untouched())
        # two proofs of one submission in the other order (each is valid for its own two scores)
        X4, s4 = wd.data(4)
        sub4 = wd.honest(X4)
        self.assertEqual(len(sub4.chunks), 2)
        rev = copy.copy(sub4)
        rev.chunks = sub4.chunks[::-1]
        with self.assertRaises(VerificationError):
            wd.alice.accept(rev)
        self.assertTrue(wd.untouched())
        self.assertEqual(wd.finish(wd.alice.accept(sub4), s4)[0].tolist(), [1] * 4)
        # Alice garbles for HER copy of what she verified: later changes of Bob's object do nothing
        ids = PR.ciphertext_ids(wd.alice.pk_digest, sub1.a, sub1.b)
        h = wd.alice.accept(sub1)
        sub1.a[:] = sub2.a
        sub1.b[:] = sub2.b
        dec, msg = wd.finish(h, s[:2])
        self.assertEqual(msg.ct_ids, ids)
        self.assertEqual(dec.tolist(), [1, 1])

    def test_a_receipt_is_used_once(self):
        wd = World(14)
        X, s = wd.data(2)
        h = wd.alice.accept(wd.honest(X))
        msg = wd.alice.garble(h, s)
        with self.assertRaises(PR.ProtocolError):       # another predicate on the same scores: not from Alice's
            wd.alice.garble(h, s + 5)                   # session (and Bob would refuse it too)
        reply = wd.bob.evaluate(msg)
        self.assertEqual(wd.alice.decode(msg.session, reply).tolist(), [1, 1])
        for again in (msg, msg.session, b"\x00" * 16, None):
            with self.assertRaises(PR.ProtocolError):
                wd.alice.decode(again, reply)

    def test_replay_of_a_submission(self):
        wd = World(15)
        X, s = wd.data(3)
        sub = wd.honest(X)
        h = wd.alice.accept(sub)
        with self.assertRaises(PR.ProtocolError):
            wd.alice.accept(sub)
        with self.assertRaises(PR.ProtocolError):
            wd.alice.accept(copy.deepcopy(sub))
        self.assertEqual(len(wd.alice._verified), 1)
        self.assertEqual(wd.finish(h, s)[0].tolist(), [1, 1, 1])

    def test_replay_under_another_nonce(self):
        wd = World(16)
        X, s = wd.data(3)
        cts, wit = wd.raw(X)
        sub = wd.prove(cts.a, cts.b, wit)
        nonce2 = wd.alice.new_nonce()
        self.assertNotEqual(nonce2, wd.nonce)
        # (i) the same message under the later nonce: the proof is bound to the first one
        moved = copy.deepcopy(sub)
        moved.nonce = nonce2
        with self.assertRaises(VerificationError):
            wd.alice.accept(moved)
        # (ii) a nonce Alice never issued
        moved.nonce = os.urandom(16)
        with self.assertRaises(PR.ProtocolError):
            wd.alice.accept(moved)
        self.assertTrue(wd.untouched())
        wd.alice.accept(sub)
        # (iii) Bob proves the SAME ciphertexts again under the later nonce.  He knows the witness, so
        # the proof is valid (a session that never saw these ciphertexts accepts it) ...
        again = wd.prove(cts.a, cts.b, wit, nonce=nonce2)
        fresh = S.AliceSession(wd.sk, wd.pk, "toy-model", "L20", proof_params=wd.pp, proof_batch=4,
                               standin=standin("committed"))
        fresh._nonces[nonce2] = set()                   # test only: the same nonce in a second session
        fresh.accept(again)
        # ... and Alice refuses it: she has accepted these ciphertexts before
        with self.assertRaisesRegex(PR.ProtocolError, "replay: a ciphertext"):
            wd.alice.accept(again)
        # also when only one ciphertext of the new submission is an old one
        X2, _ = wd.data(2)
        c2, w2 = wd.raw(X2)
        c2.a[1], c2.b[1] = cts.a[0], cts.b[0]
        for f in ("x", "u", "R", "Rlow", "mu", "nu"):
            getattr(w2, f)[1] = getattr(wit, f)[0]
        part = wd.prove(c2.a, c2.b, w2, nonce=nonce2)
        fresh2 = S.AliceSession(wd.sk, wd.pk, "toy-model", "L20", proof_params=wd.pp, proof_batch=4,
                                standin=standin("committed"))
        fresh2._nonces[nonce2] = set()
        fresh2.accept(part)
        with self.assertRaisesRegex(PR.ProtocolError, "replay: a ciphertext"):
            wd.alice.accept(part)
        self.assertEqual(len(wd.alice._verified), 1)
        self.assertFalse(wd.alice._nonces[nonce2])

    def test_query_index_is_accepted_once(self):
        wd = World(17)
        X, s = wd.data(4)
        wd.alice.accept(wd.honest(X[:2]))
        wd.bob._next[wd.nonce] = 1                      # a Bob who reuses index 1 for fresh ciphertexts
        with self.assertRaisesRegex(PR.ProtocolError, "replay: a query index"):
            wd.alice.accept(wd.honest(X[2:]))
        wd.bob._next[wd.nonce] = 2
        wd.alice.accept(wd.honest(X[2:]))
        self.assertEqual(wd.alice._nonces[wd.nonce], {0, 1, 2, 3})

    def test_other_model_layer_or_key(self):
        X = np.random.default_rng(0).integers(-128, 128, size=(2, D_TOY))
        for kw in (dict(bob_layer="L21"), dict(bob_model="other-model")):
            wd = World(18, **kw)
            with self.assertRaises(VerificationError):
                wd.alice.accept(wd.honest(X))
            self.assertTrue(wd.untouched())
        # ciphertexts and proof made for another public key of the same shape
        wd, other = World(18), World(19, key_seed=2)
        self.assertNotEqual(wd.pk.digest(), other.pk.digest())
        sub = other.bob.phase1(X, wd.nonce)
        with self.assertRaises(VerificationError):
            wd.alice.accept(sub)
        self.assertTrue(wd.untouched())

    def test_decision_layout_is_bound(self):
        wd = World(20)
        X, s = wd.data(4)
        cts, wit = wd.raw(X, np.array([2, 2]))
        sub = wd.prove(cts.a, cts.b, wit, np.array([2, 2]))
        for sizes in (np.array([4]), np.ones(4, dtype=np.int64), np.array([1, 3]), np.array([2, 2, 1]),
                      np.array([2, 0, 2]), np.array([2, 2]).astype(np.uint8), [2, 2], None):
            bad = copy.deepcopy(sub)
            bad.sizes = sizes
            with self.assertRaises(REFUSED):
                wd.alice.accept(bad)
        self.assertTrue(wd.untouched())
        dec, msg = wd.finish(wd.alice.accept(sub), np.repeat([s[:2].max(), s[2:].max() + 1], 2))
        self.assertEqual(dec.tolist(), [1, 0])

    def test_alice_pins_the_proof_parameters(self):
        X = np.random.default_rng(1).integers(-128, 128, size=(3, D_TOY))
        wd = World(21, bob_queries=8)                   # Bob proves with fewer PCS queries
        with self.assertRaises(VerificationError):
            wd.alice.accept(wd.honest(X))
        wd = World(21, bob_batch=2)                     # Bob cuts the scores into other proofs
        with self.assertRaises(PR.ProtocolError):
            wd.alice.accept(wd.honest(X))
        wd = World(21, kind="revealed")                 # Bob proves in the other proof mode / stand-in
        st = S.TransparentStandIn()
        bob = S.BobSession(wd.pk, wd.key_proof, wd.prm, "toy-model", "L20", standin=st, proof_batch=4,
                           proof_params=dp.DeferredParams(queries=TQ, mask_x=False), key_proof_params=KPP)
        with self.assertRaises(VerificationError):
            wd.alice.accept(bob.phase1(X, wd.nonce))
        self.assertTrue(wd.untouched())
        with self.assertRaises(ValueError):             # a session cannot mix a stand-in and a proof mode
            S.AliceSession(wd.sk, wd.pk, "m", "l", standin=st, proof_params=dp.DeferredParams(mask_x=True))
        with self.assertRaises(ValueError):             # Bob must state the parameter set he agreed to
            S.BobSession(wd.pk, wd.key_proof, None, "m", "l", key_proof_params=KPP)
        with self.assertRaises(VerificationError):      # and the key must be for that set
            S.BobSession(wd.pk, wd.key_proof, K.preset("demo"), "m", "l", key_proof_params=KPP)

    def test_bob_session_needs_alices_key_proof(self):
        """No BobSession without a verified proof that Alice's key is well formed."""
        wd = World(22)
        with self.assertRaises(TypeError):              # the proof is a required argument
            S.BobSession(wd.pk, wd.prm, "toy-model", "L20")
        _, _, other_pk, other_proof = toy_key(2)
        for bad in (None, other_proof, wd.pk, b"proof"):
            with self.assertRaises(VerificationError):
                S.BobSession(wd.pk, bad, wd.prm, "toy-model", "L20", key_proof_params=KPP)
        with self.assertRaises(VerificationError):      # the proof of this key with another key
            S.BobSession(other_pk, wd.key_proof, wd.prm, "toy-model", "L20", key_proof_params=KPP)
        with self.assertRaises(VerificationError):      # Bob pins the proof parameters (241 queries by default)
            S.BobSession(wd.pk, wd.key_proof, wd.prm, "toy-model", "L20")
        evil = copy.deepcopy(wd.pk)                     # one body of the key changed after the proof was made
        evil.bodies[3, 7] = U64((int(evil.bodies[3, 7]) + DELTA) % P)
        with self.assertRaises(VerificationError):
            S.BobSession(evil, wd.key_proof, wd.prm, "toy-model", "L20", key_proof_params=KPP)
        # Alice makes the proof from her session, once per key; Bob then works with the canonical copy
        proof = wd.alice.prove_key(wd.w, params=KPP)
        bob = S.BobSession(wd.pk, proof, wd.prm, "toy-model", "L20", key_proof_params=KPP,
                           proof_params=wd.pp, proof_batch=4, standin=standin("committed"))
        self.assertTrue(bob.bob.key_proven)
        self.assertIsNot(bob.pk, wd.pk)
        self.assertEqual(bob.bob.bounds["error_bound"], 32)          # the proven bound, not keygen's 20
        X, s = wd.data(2)
        h = wd.alice.accept(bob.phase1(X, wd.nonce))
        msg = wd.alice.garble(h, s)
        self.assertEqual(wd.alice.decode(msg, bob.evaluate(msg)).tolist(), [1, 1])


class TestCheatingBobFailsAtVerification(unittest.TestCase):
    """The Bob-side forgeries of tests/test_deferred.py.  There the plain
    check Relation.check_witness stood in for the proof and garbling went on
    regardless; here AliceSession.accept refuses, so nothing is garbled."""

    def setUp(self):
        self.wd = wd = World(31, proof_batch=4)
        self.X, self.s = wd.data(5)
        self.cts, self.wit = wd.raw(self.X)
        self.thr = self.s.copy()
        self.thr[::2] += 1
        self.ref = PR.plain_decisions(self.s, self.thr)

    def refused(self, sub):
        with self.assertRaises(VerificationError):
            self.wd.alice.accept(sub)
        self.assertTrue(self.wd.untouched())

    def test_shifted_score(self):
        """Bob adds DELTA * 2^31 to slot 0.  Unproven, every decision flips with valid labels."""
        wd = self.wd
        honest = wd.prove(self.cts.a, self.cts.b, self.wit)
        b = self.cts.b.copy()
        b[:, 0] = (b[:, 0].astype(object) + DELTA * (1 << 31)) % P
        # control: what happens when no proof is checked (the garbled-circuit layer alone)
        forged = PR.CiphertextBatch(self.cts.a.copy(), b.copy(), [])
        msg, st = wd.alice.alice.garble_unverified(forged, self.thr)
        cheat = PR.Bob._without_key_proof(wd.pk, rng=np.random.default_rng(5))    # a cheating Bob
        for old, new in zip(self.cts.ids, msg.ct_ids):
            cheat.store[new], cheat.group[new] = wd.bob.bob.store[old], wd.bob.bob.group[old]
        reply = cheat.phase2(msg)
        self.assertTrue(reply.ok.all())
        self.assertEqual(wd.alice.alice.decode(st, reply).tolist(), (1 - self.ref).tolist())
        # (a) the honest proof with the forged ciphertexts
        bad = copy.deepcopy(honest)
        bad.b = b.copy()
        self.refused(bad)
        # (b) a cheating prover run on the forged ciphertexts with the honest witness
        with self.assertRaises(ValueError):             # the honest prover code refuses to start
            wd.prove(self.cts.a, b, self.wit)
        self.refused(wd.prove(self.cts.a, b, self.wit, unsafe=True))
        # (c) ... with bit 31 of R flipped in the witness (slot 0 is then consistent, nothing else is)
        wit = copy.deepcopy(self.wit)
        wit.R[:, 31] ^= 1
        self.refused(wd.prove(self.cts.a, b, wit, unsafe=True))
        # the honest submission is accepted and gives the right bits
        dec, _ = wd.finish(wd.alice.accept(honest), self.thr)
        self.assertEqual(dec.tolist(), self.ref.tolist())

    def test_mask_bits_that_differ_from_the_committed_ones(self):
        """Authentication slots built for R' while slot 0 is masked with r."""
        wd = self.wd
        x, u, R, Rlow, mu, nu = self.wit.one(0)
        R2 = R.copy()
        R2[31] ^= 1
        out = wd.bob.rel.apply(x, u, R2, Rlow, mu, nu)
        r = sum(int(R[t]) << t for t in range(32))
        r2 = sum(int(R2[t]) << t for t in range(32))
        n = wd.pk.n
        out[n] = U64((int(out[n]) + DELTA * (r - r2)) % P)
        a, b = self.cts.a.copy(), self.cts.b.copy()
        a[0], b[0] = out[:n], out[n:]
        self.refused(wd.prove(a, b, self.wit, unsafe=True))          # witness with R
        wit = copy.deepcopy(self.wit)
        wit.R[0] = R2
        self.refused(wd.prove(a, b, wit, unsafe=True))               # witness with R'

    def test_pad_that_is_not_a_bit(self):
        """nu[5][31] = 5: the linear relation holds, only the bit check can refuse it."""
        wd = self.wd
        wit = copy.deepcopy(self.wit)
        wit.nu = wit.nu.astype(np.int64)
        wit.nu[1, 5, 31] = 5
        out = wd.bob.rel.apply(*wit.one(1))
        a, b = self.cts.a.copy(), self.cts.b.copy()
        a[1], b[1] = out[:wd.pk.n], out[wd.pk.n:]
        with self.assertRaises(ValueError):             # the honest prover code refuses a non-bit tail
            wd.prove(a, b, wit)
        self.refused(wd.prove(a, b, wit, unsafe=True))

    def test_tampered_authentication_slot(self):
        wd = self.wd
        b = self.cts.b.copy()
        b[:, 1 + 4 * 31] = (b[:, 1 + 4 * 31].astype(object) + 4 * DELTA) % P      # payload + 1 on wire 31
        bad = wd.prove(self.cts.a, self.cts.b, self.wit)
        bad.b = b.copy()
        self.refused(bad)
        self.refused(wd.prove(self.cts.a, b, self.wit, unsafe=True))

    def test_ciphertext_of_other_activations(self):
        """The ciphertext encrypts the score of x' while the proof of inference (here: the
        stand-in) bound x."""
        wd = self.wd
        X2 = -self.X - 1
        cts2, wit2 = wd.raw(X2)
        # an honest relation proof for x', whose activation claims do not match the bound x
        self.refused(wd.prove(cts2.a, cts2.b, wit2, bound_x=self.X))
        # a proof that names x for the ciphertexts of x'
        wit3 = copy.deepcopy(wit2)
        wit3.x = self.X.copy()
        self.refused(wd.prove(cts2.a, cts2.b, wit3, unsafe=True))
        # control: with x' bound, the same ciphertexts are accepted
        wd.alice.accept(wd.prove(cts2.a, cts2.b, wit2))

    def test_missing_or_extra_ciphertexts(self):
        wd = self.wd
        sub = wd.prove(self.cts.a, self.cts.b, self.wit)             # 5 scores: proofs for 4 + 1
        short = copy.deepcopy(sub)
        short.a, short.b, short.sizes = sub.a[:4].copy(), sub.b[:4].copy(), np.ones(4, dtype=np.int64)
        with self.assertRaises(REFUSED):                # one proof too many
            wd.alice.accept(short)
        short.chunks = short.chunks[:1]                 # the first proof alone, for its four ciphertexts:
        wd.alice.verify_only(short)                     # a complete, valid submission of 4 scores
        short3 = copy.deepcopy(short)
        short3.a, short3.b, short3.sizes = sub.a[:3].copy(), sub.b[:3].copy(), np.ones(3, dtype=np.int64)
        with self.assertRaises(REFUSED):                # a proof for 4 scores does not cover 3 of them
            wd.alice.accept(short3)
        self.assertTrue(wd.untouched())

    def test_phase2_rules_are_unchanged(self):
        """After an accepted proof Bob can still only return the label or not; and he still
        evaluates one circuit per ciphertext, for declared decisions only."""
        wd = self.wd
        sizes = np.array([2, 3])
        cts, wit = wd.raw(self.X, sizes)
        h = wd.alice.accept(wd.prove(cts.a, cts.b, wit, sizes))
        thr = np.repeat([self.s[:2].max(), self.s[2:].max() + 1], sizes)
        # a cheating Alice who goes around her session and asks token by token: Bob refuses
        tokenwise, _ = wd.alice.alice.garble_unverified(cts, thr)
        with self.assertRaises(PR.ProtocolError):
            wd.bob.evaluate(tokenwise)
        msg = wd.alice.garble(h, thr)
        reply = wd.bob.evaluate(msg)
        with self.assertRaises(PR.ProtocolError):       # one garbled circuit per ciphertext, ever
            wd.bob.evaluate(msg)
        forged = PR.BobReply(labels=reply.labels.copy(), ok=reply.ok.copy())
        forged.labels[1, 0] ^= U64(1)                   # a label Bob did not get from the circuit
        st = copy.deepcopy(wd.alice._pending[msg.session])
        self.assertEqual(wd.alice.alice.decode(st, forged).tolist(), [1, -1])
        self.assertEqual(wd.alice.decode(msg, reply).tolist(), [1, 0])


class EvilInt(int):
    """An int that claims to equal everything."""
    def __eq__(self, other):
        return True

    def __ne__(self, other):
        return False

    def __lt__(self, other):
        return False

    def __ge__(self, other):
        return True

    __hash__ = int.__hash__


class ShortList(list):
    """len() tells the truth, iteration yields nothing."""
    def __iter__(self):
        return iter(())


class LyingArray(np.ndarray):
    """An ndarray subclass (it could override shape, dtype, comparisons, ...)."""


class LyingBytes(bytes):
    """A bytes subclass that claims to equal (and hash like) anything."""
    def __eq__(self, other):
        return True

    def __hash__(self):
        return 0


class TestMisbehavingSubmissions(unittest.TestCase):
    """A submission is a Python object, not bytes: Alice rebuilds it from exact
    types (zkprobe/canon.py) and checks every size herself."""

    def test_refused_and_nothing_recorded(self):
        wd = World(41, proof_batch=2)
        X, s = wd.data(3)
        sub = wd.honest(X)

        class Duck:
            pass
        duck = Duck()
        duck.__dict__.update(sub.__dict__)
        cases = [None, duck, sub.chunks[0], PR.CiphertextBatch(sub.a, sub.b, [])]

        def variant(**changes):
            bad = copy.copy(sub)
            for k, v in changes.items():
                setattr(bad, k, v)
            cases.append(bad)
        variant(first_index=EvilInt(0))
        variant(first_index=-1)
        variant(first_index=True)
        variant(first_index=1 << 60)
        variant(nonce=LyingBytes(wd.nonce))
        variant(nonce=bytearray(wd.nonce) + b"x")
        variant(a=sub.a.view(LyingArray))
        variant(a=sub.a.astype(object))
        variant(a=[row for row in sub.a])
        variant(a=sub.a[:, :-1].copy())
        variant(a=sub.a.astype(np.int64))
        variant(b=sub.b[:-1].copy())
        variant(b=sub.b[:, :-1].copy())
        nc = sub.a.copy()
        nc[0, 0] = U64(P)                               # not a canonical field element
        variant(a=nc)
        nc = sub.a.copy()
        nc[0, 0] = U64((int(nc[0, 0]) + 1) % P)
        variant(a=nc)
        variant(sizes=ShortList([1, 1, 1]))
        variant(sizes=np.array([1.0, 1.0, 1.0]))
        variant(chunks=ShortList(sub.chunks))
        variant(chunks=tuple(sub.chunks))
        variant(chunks=sub.chunks[:1])
        variant(chunks=sub.chunks + sub.chunks[:1])
        variant(chunks=sub.chunks[::-1])
        variant(extra=EvilInt(1))
        for field, value in (("bindings", ShortList(sub.chunks[0].bindings)), ("bindings", sub.chunks[0].bindings[:1]),
                             ("bindings", [LyingBytes(sub.chunks[0].bindings[0])] * 2),
                             ("bindings", sub.chunks[0].bindings[::-1]),
                             ("openings", ShortList(sub.chunks[0].openings)), ("openings", [None, None]),
                             ("openings", sub.chunks[0].openings[::-1]), ("proof", None),
                             ("proof", sub.chunks[1].proof), ("proof", sub.chunks[0].openings[0])):
            ch = copy.copy(sub.chunks[0])
            setattr(ch, field, value)
            variant(chunks=[ch, sub.chunks[1]])
        pr = copy.copy(sub.chunks[0].proof)
        pr.y_x = pr.y_x.view(LyingArray)
        ch = copy.copy(sub.chunks[0])
        ch.proof = pr
        variant(chunks=[ch, sub.chunks[1]])
        self.assertGreater(len(cases), 35)
        for i, bad in enumerate(cases):
            with self.assertRaises(REFUSED, msg="case %d" % i):
                wd.alice.accept(bad)
            self.assertTrue(wd.untouched(), "case %d" % i)
        dec, _ = wd.finish(wd.alice.accept(sub), s)     # none of this burnt the honest submission
        self.assertEqual(dec.tolist(), [1, 1, 1])


class TestGpuSession(unittest.TestCase):
    """Bob on the GPU (CuPy linear step, proof backend "gpu"), Alice on the host.
    Skipped without a CUDA device."""

    @classmethod
    def setUpClass(cls):
        try:
            import cupy as cp
            cp.cuda.runtime.getDeviceCount()
            cp.arange(4).sum()
        except Exception as exc:
            raise unittest.SkipTest("no CuPy / CUDA device: %s" % type(exc).__name__)
        cls.cp = cp

    def test_gpu_prover_host_verifier(self):
        wd = World(61, proof_batch=32)
        bob = S.BobSession(wd.pk, wd.key_proof, wd.prm, "toy-model", "L20", proof_params=wd.pp,
                           proof_batch=32, standin=standin("committed"), xp=self.cp, backend="gpu",
                           rng=np.random.default_rng(7), key_proof_params=KPP)
        cpu = S.BobSession(wd.pk, wd.key_proof, wd.prm, "toy-model", "L20", proof_params=wd.pp,
                           proof_batch=32, standin=standin("committed"), rng=np.random.default_rng(7),
                           key_proof_params=KPP)
        sizes = np.array([1, 30, 2])                    # 33 scores: one proof of 32 (limb products and the
        X, s = wd.data(33)                              # first sumcheck rounds on the device), one of 1 (kernel)
        thr = np.repeat([s[0] + 1, s[1:31].max(), s[31:].max() + 1], sizes)
        sub = bob.phase1(X, wd.nonce, sizes)
        ref = cpu.bob.phase1(X, sizes)[0]               # same randomness: the same ciphertexts
        self.assertTrue(np.array_equal(sub.a, ref.a) and np.array_equal(sub.b, ref.b))
        bad = copy.deepcopy(sub)
        bad.b[32, 5] = U64((int(bad.b[32, 5]) + 1) % P)
        with self.assertRaises(VerificationError):
            wd.alice.accept(bad)
        msg = wd.alice.garble(wd.alice.accept(sub), thr)
        self.assertEqual(wd.alice.decode(msg, bob.evaluate(msg)).tolist(), [0, 1, 0])


class TestKnownLimitations(unittest.TestCase):
    def test_KNOWN_LIMITATION_range_of_x_is_not_proven(self):
        """NOT a protection, a documented assumption (docs/DEFERRED.md): the
        proof shows the linear relation and the bits of the tail; that x is an
        8-bit vector is the job of the proof of inference.  With the default
        stand-in (a hiding commitment to [x | mask]) a ciphertext built from
        activations far outside the range is ACCEPTED.  Alice's decoding is
        then no longer exact: here her garbling stops on a slot outside the
        decodable range, an event that depends on her secret errors.  The two
        stand-ins that reveal the table refuse the submission."""
        outcomes = {}
        for kind in ("committed", "transparent", "revealed"):
            wd = World(51, kind=kind, proof_batch=2)
            X = np.full((2, D_TOY), 1 << 28, dtype=np.int64)       # 8-bit range: [-128, 127]
            X[1] = -X[1]
            rel = wd.bob.rel
            rd = wd.bob.bob.rand
            wit = PR.WitnessBatch(x=X, u=rd.bits((2, rel.m)), R=rd.bits((2, 32)), Rlow=rd.bits((2, 32)),
                                  mu=rd.bits((2, K.C, 30)), nu=rd.bits((2, K.C, 32)))
            outs = np.stack([rel.apply(*wit.one(i)) for i in range(2)])     # a TRUE instance of the relation
            sub = wd.prove(outs[:, :wd.pk.n], outs[:, wd.pk.n:], wit)
            try:
                h = wd.alice.accept(sub)
            except VerificationError:
                outcomes[kind] = "refused"
                self.assertTrue(wd.untouched())
                continue
            try:
                wd.alice.garble(h, 0)
                outcomes[kind] = "accepted, garbled"
            except PR.ProtocolError as exc:
                self.assertIn("decodable range", str(exc))
                outcomes[kind] = "accepted, decryption failure"
        self.assertEqual(outcomes, {"committed": "accepted, decryption failure", "transparent": "refused",
                                    "revealed": "refused"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
