"""Delegated probe verification (zkprobe/delegate.py).

    PYTHONPATH=. python3 tests/test_delegate.py            # small + d=4096, n=1024
    PYTHONPATH=. python3 tests/test_delegate.py 16384 2560 [m1]
"""
import copy
import sys
import time

import numpy as np

from zkprobe import lwe
from zkprobe.errors import VerificationError
from zkprobe.field import P
from zkprobe.probe import verify_probe, _verify_probe_nocontext, ProbeProof, ProbeContext, hash_b
from zkprobe.transcript import Transcript
from zkprobe import delegate as D

NONCE = b"delegate-test-nonce-0001"


def _rejects(fn):
    try:
        fn()
    except VerificationError:
        return True
    return False


def _unverified_handle(pc, com):
    """TEST ONLY: a handle built from a commitment WITHOUT recomputing its root (it
    deliberately uses the module-private key).  It stands for "Alice holds a handle for
    this root", so that the opening check itself can be tested against a commitment to
    another matrix.  Real code obtains a handle from verify_delegation_setup only."""
    return D.VerifiedDelegation(D._HANDLE_KEY, bytes(pc.seed), int(pc.d), int(pc.n), hash_b(pc.b),
                                com.blowup, com.queries, com.m1, com.root)


def run(d, n, m1=None, seed=1, verbose=True, other_matrix=True):
    rng = np.random.default_rng(seed)
    prm = lwe.LweParams(n=n, delta_bits=30)
    S = lwe.keygen(rng, prm)
    sd = b"delegate-test-seed-%d-%d" % (d, n)
    A = lwe.expand_matrix(sd, d, n)
    w = rng.integers(-127, 128, size=d)
    pc = lwe.encrypt_probe(w, S, sd, prm, rng, A=A)
    x = rng.integers(-127, 128, size=d)
    ct = lwe.eval_probe(A, pc.b, x)
    ctx = ProbeContext.build(pc, prm, NONCE)

    # BOB's one-time setup (prover side): gives him the opening state, registers nothing
    key = D.setup_delegation(A, pc.b, m1=m1)
    com = key.com
    # ALICE's own verification of the commitment she received: she expands A from the
    # seed and recomputes the root (O(d*n), once per probe); only this gives her a handle
    assert _rejects(lambda: D.verify_probe_delegated(pc, ct, None, com, Transcript(b"t"), ctx))
    t0 = time.perf_counter()
    handle = D.verify_delegation_setup(pc, None, com)
    t_setup_alice = time.perf_counter() - t0
    assert type(handle) is D.VerifiedDelegation and handle.root == com.root and handle.m1 == com.m1
    assert handle.commitment() == com
    tm = {"alice_setup_seconds": t_setup_alice}
    t0 = time.perf_counter()
    proof, claim_p = D.prove_probe_delegated(pc, A, x, ct, key, Transcript(b"t"), context=ctx, timings=tm)
    t_prove = time.perf_counter() - t0

    # completeness
    t0 = time.perf_counter()
    claim_d = D.verify_probe_delegated(pc, ct, proof, handle, Transcript(b"t"), ctx)
    t_vd = time.perf_counter() - t0
    # the non-delegated verifier on the same transcript prefix: same claim
    tr = Transcript(b"t")
    D.absorb_commitment(tr, handle.commitment())
    t0 = time.perf_counter()
    claim_n = verify_probe(pc, A, ct, proof.probe_proof, tr, ctx)
    t_vn = time.perf_counter() - t0
    assert claim_d.to_bytes() == claim_n.to_bytes() == claim_p.to_bytes()
    # the context is a required argument, and another nonce does not verify
    try:
        D.verify_probe_delegated(pc, ct, proof, handle, Transcript(b"t"))
        raise AssertionError("verify_probe_delegated accepted a call without context")
    except TypeError:
        pass
    assert _rejects(lambda: D.verify_probe_delegated(
        pc, ct, proof, handle, Transcript(b"t"), ProbeContext.build(pc, prm, b"another-nonce-0000002")))

    def ver(pf, h=handle, ct_=ct):
        return D.verify_probe_delegated(pc, ct_, pf, h, Transcript(b"t"), ctx)

    # 1. wrong claimed c~(r)
    bad = copy.deepcopy(proof)
    bad.c_r = bad.c_r.copy(); bad.c_r[0] = (int(bad.c_r[0]) + 1) % P
    assert _rejects(lambda: ver(bad))
    # 1b. wrong c~(r) AND y adjusted so that the final sumcheck check passes:
    #     only the opening can catch it.
    from zkprobe.field import e_mul, e_inv
    bad = copy.deepcopy(proof)
    two = np.array([2, 0], dtype=np.uint64)
    bad.c_r = e_mul(proof.c_r, two)
    bad.y = e_mul(proof.y, e_inv(two))
    try:
        ver(bad); raise AssertionError("accepted c~(r) * 2, y / 2")
    except VerificationError as e:
        assert "delegate" in str(e), str(e)
    # 2. tampered opening: u, u_prox, a column, a Merkle path
    for field, pos in (("u", (3, 0)), ("u_prox", (5, 1)), ("columns", (7, 2))):
        bad = copy.deepcopy(proof)
        arr = getattr(bad.opening, field)
        arr[pos] = (int(arr[pos]) + 1) % P
        assert _rejects(lambda: ver(bad)), field
    bad = copy.deepcopy(proof)
    bad.opening.paths[0][0] = bytes(32)
    assert _rejects(lambda: ver(bad))
    if d * n <= 1 << 16:   # chunked commitment == ligero.commit
        from zkprobe.pcs import ligero
        c0, _ = ligero.commit(D.matrix_table(A, pc.b), ligero.PCSParams(m1=com.m1))
        c1, _ = D.commit_chunked(D.matrix_table(A, pc.b), ligero.PCSParams(m1=com.m1), chunk_elems=300)
        assert c0 == com == c1
    # 3. commitment to a different matrix
    if not other_matrix:
        key2 = None
        fake = type(com)(bytes(32), com.m, com.m1, com.m2, com.blowup, com.queries)
        assert _rejects(lambda: D.verify_delegation_setup(pc, A, fake))
        assert _rejects(lambda: ver(proof, h=fake))                       # a commitment is not a handle
        assert _rejects(lambda: ver(proof, h=_unverified_handle(pc, fake)))
        return _report(d, n, com, key, t_prove, tm, t_vd, t_vn, proof, verbose, "ALL CHECKS OK except different-matrix setup (skipped)")
    A2 = A.copy(); A2[d // 2, n // 3] = (int(A2[d // 2, n // 3]) + 1) % P
    key2 = D.setup_delegation(A2, pc.b, m1=m1)      # BOB's call: whitelists nothing
    assert key2.com.root != com.root
    #   Alice cannot obtain a handle for it, with or without Bob's matrix as "cache"
    assert _rejects(lambda: D.verify_delegation_setup(pc, None, key2.com))
    assert _rejects(lambda: D.verify_delegation_setup(pc, A2, key2.com))
    assert _rejects(lambda: ver(proof, h=key2.com))
    #   (a) honest prover, verifier holds (test-only) a handle for the other root
    h2 = _unverified_handle(pc, key2.com)
    assert _rejects(lambda: ver(proof, h=h2))
    #   (b) prover opens against the other commitment, verifier holds the right one
    pf2, _ = D.prove_probe_delegated(pc, A, x, ct, key2, Transcript(b"t"), context=ctx)
    assert _rejects(lambda: ver(pf2))
    #   (c) both sides use the commitment to A2 but the sumcheck is about A
    assert _rejects(lambda: ver(pf2, h=h2))
    # 4. wrong output ciphertext
    ct_bad = (ct[0], np.uint64((int(ct[1]) + 1) % P))
    assert _rejects(lambda: ver(proof, ct_=ct_bad))

    return _report(d, n, com, key, t_prove, tm, t_vd, t_vn, proof, verbose, "ALL CHECKS OK")


def _report(d, n, com, key, t_prove, tm, t_vd, t_vn, proof, verbose, status):
    res = dict(d=d, n=n, m1=com.m1, m2=com.m2, queries=com.queries,
               setup_s=key.setup_seconds, alice_setup_s=tm["alice_setup_seconds"], prove_total_s=t_prove,
               prover_overhead_s=tm["opening_seconds"], verify_delegated_s=t_vd,
               verify_plain_s=t_vn, proof_plain_bytes=proof.probe_proof.size_bytes,
               proof_delegated_bytes=proof.size_bytes)
    if verbose:
        print("d=%d n=%d m1=%d (R=%d rows, K=%d cols) t=%d: setup Bob %.2fs, Alice's own check %.2fs "
              "| prover overhead %.3fs "
              "(total %.3fs) | verify delegated %.3fs vs plain %.3fs | proof %d B vs %d B | %s"
              % (d, n, com.m1, 1 << com.m1, 1 << com.m2, com.queries, res["setup_s"], res["alice_setup_s"],
                 res["prover_overhead_s"], t_prove, t_vd, t_vn, res["proof_delegated_bytes"],
                 res["proof_plain_bytes"], status), flush=True)
    return res


def _forge(pc_stmt, A, b_used, x, ct_claim, com_stmt, state, d, n, tr):
    """Malicious Bob (review 5): the transcript the verifier sees (pc_stmt,
    ct_claim, com_stmt), but c is built from (A, b_used) and patched in entry
    0 so that <x, c'> = v(ct_claim); the evaluation row u is patched alike."""
    from zkprobe.field import to_np, e_add, e_sub, e_mul_base, e_sum, e_powers, from_int
    from zkprobe.mle import pad_pow2
    from zkprobe.probe import batch_columns, DOMAIN
    from zkprobe.sumcheck import prove_product_sumcheck
    from zkprobe.pcs import ligero as L, _gl as g
    U64 = np.uint64
    D.absorb_commitment(tr, com_stmt)
    a_host = np.asarray(to_np(ct_claim[0])); b_host = np.asarray(to_np(ct_claim[1])).reshape(())
    tr.absorb("domain", DOMAIN); tr.absorb("shape", (d, n)); tr.absorb("poly_id", "activations"); tr.absorb("seed", pc_stmt.seed)
    tr.absorb("b", pc_stmt.b); tr.absorb("a_out", a_host); tr.absorb("b_out", b_host)
    gamma = tr.challenge_ext()
    gp = e_powers(np.asarray(gamma), n + 1)
    v = to_np(e_add(e_sum(e_mul_base(gp[:n], a_host), 0), e_mul_base(gp[n], b_host)))
    c = pad_pow2(batch_columns(A, b_used, gp), axis=0)
    xf = pad_pow2(from_int(np.asarray(x)), axis=0)
    delta = e_mul_base(e_sub(v, e_sum(e_mul_base(c, xf), 0)), U64(pow(int(xf[0]), P - 2, P)))
    c2 = c.copy(); c2[0] = e_add(c[0], delta)
    msgs, r, y, c_r = prove_product_sumcheck(xf, c2, v, tr, label="probe/sumcheck")
    tr.absorb("probe/y", y)
    w_row, w_col = D._weights(com_stmt, d, n, gamma, r)
    u = g.ext_combine_rows(w_row, state.M).copy()
    u[0] = e_add(u[0], delta)
    D._absorb_open(tr, com_stmt, c_r)
    rho = L._draw_rho(tr, 1 << com_stmt.m1)
    u_prox = g.ext_combine_rows(rho, state.M)
    D._absorb_rows(tr, u, u_prox)
    idx = L._draw_indices(tr, com_stmt.queries, com_stmt.n_cols)
    cols = np.ascontiguousarray(state.enc_t[idx]).astype(U64).reshape(len(idx), 1 << com_stmt.m1)
    return D.DelegatedProbeProof(msgs, y, c_r, L.OpeningProof(u, u_prox, cols,
                                                              [L._merkle_path(state.layers, j) for j in idx]))


def parameter_and_binding_attacks(d=16, n=7):
    """Review 5: (2) a commitment with the right root declaring few queries,
    (3) a commitment to [A | b1] used for a statement whose vector is b2.
    Re-review of 15 December (evening), S4: (4) Bob's own setup call must not make any
    commitment acceptable, (5) the handle is bound to the seed, (d, n) and the blow-up,
    not only to b."""
    import dataclasses
    rng = np.random.default_rng(1)
    prm = lwe.LweParams(n=n, delta_bits=30)
    S = lwe.keygen(rng, prm)
    sd = b"rev-seed-%d-%d" % (d, n)
    A = lwe.expand_matrix(sd, d, n)
    wv = rng.integers(-127, 128, size=d)
    pc = lwe.encrypt_probe(wv, S, sd, prm, rng, A=A)
    x = rng.integers(1, 128, size=d)
    ct = lwe.eval_probe(A, pc.b, x)
    bad_ct = (ct[0], np.asarray((int(np.asarray(ct[1]).reshape(())) + (1 << 40)) % P, dtype=np.uint64))
    key = D.setup_delegation(A, pc.b)                       # Bob
    handle = D.verify_delegation_setup(pc, None, key.com)   # Alice (241 queries, blow-up 4)
    vnc = D._verify_probe_delegated_nocontext                # (context-free: these are opening tests)
    # 2. queries chosen by the prover (same root): false ciphertext must be rejected
    for q in (0, 1, 2, 4):
        k2 = D.setup_delegation(A, pc.b, queries=q, m1=key.com.m1)
        assert k2.com.root == key.com.root
        assert _rejects(lambda: D.verify_delegation_setup(pc, None, k2.com))     # declares q queries
        for i in range(20):
            pf = _forge(pc, A, pc.b, x, bad_ct, k2.com, k2.state, d, n, Transcript(b"q%d" % i))
            assert _rejects(lambda: vnc(pc, bad_ct, pf, handle, Transcript(b"q%d" % i))), q
            assert _rejects(lambda: vnc(pc, bad_ct, pf, k2.com, Transcript(b"q%d" % i))), q
        # the honest proof under these parameters: rejected by default, accepted
        # only when Alice herself asks for q queries
        if q:
            pf, _ = D.prove_probe_delegated(pc, A, x, ct, k2, Transcript(b"h"))
            assert _rejects(lambda: vnc(pc, ct, pf, handle, Transcript(b"h")))
            hq = D.verify_delegation_setup(pc, None, k2.com, queries=q)
            vnc(pc, ct, pf, hq, Transcript(b"h"))

    class Q(int):                       # value 0, int() == 241
        def __int__(self):
            return 241

    class B(bytes):
        pass

    pf, _ = D.prove_probe_delegated(pc, A, x, ct, key, Transcript(b"h"))
    vnc(pc, ct, pf, handle, Transcript(b"h"))
    for kw in ({"queries": Q(0)}, {"queries": Q(241)}, {"blowup": 1}, {"blowup": 2}, {"m2": key.com.m2 - 1},
               {"root": B(key.com.root)}, {"root": key.com.root[:31]}, {"m1": True}):
        bad = dataclasses.replace(key.com, **kw)
        assert _rejects(lambda: D.verify_delegation_setup(pc, None, bad)), kw
        assert _rejects(lambda: vnc(pc, ct, pf, bad, Transcript(b"h"))), kw
    # 3. com([A | b1]) for the statement pc2 (same seed / A, other b)
    rng2 = np.random.default_rng(99)
    pc2 = lwe.encrypt_probe(rng2.integers(-127, 128, size=d), S, sd, prm, rng2, A=A)
    pf3 = _forge(pc2, A, pc.b, x, ct, key.com, key.state, d, n, Transcript(b"b"))
    try:
        vnc(pc2, ct, pf3, handle, Transcript(b"b"))
        raise AssertionError("accepted com([A|b1]) for the statement b2")
    except VerificationError as e:
        assert "another probe ciphertext" in str(e), str(e)
    assert _rejects(lambda: D.verify_delegation_setup(pc2, A, key.com))     # root is not that of [A | b2]
    # verify_delegation_setup: Alice checks a commitment she received
    A2 = A.copy(); A2[1, 2] = (int(A2[1, 2]) + 1) % P
    assert _rejects(lambda: D.verify_delegation_setup(pc, A2, key.com))     # "cache" is not the expansion
    assert D.verify_delegation_setup(pc, A, key.com).root == key.com.root
    assert D.verify_delegation_setup(pc).root == key.com.root              # com=None: she just computes it
    assert D.verify_delegation_setup(pc, None, key.com.root).root == key.com.root   # bare root

    # 4. (S4) Bob's own setup call whitelists nothing.  There is no registry at all, and
    #    a commitment object is never accepted in place of Alice's handle.
    assert not hasattr(D, "_VERIFIED") and not hasattr(D, "_register")
    ctx = ProbeContext.build(pc, prm, NONCE)
    k0 = int(np.flatnonzero(S != 0)[0])
    A_evil = A.copy()
    A_evil[0, k0] = (int(A_evil[0, k0]) + (1000 << 30) * pow(int(x[0]), P - 2, P)) % P
    key_bob = D.setup_delegation(A_evil, pc.b)               # Bob, same process as Alice
    ct_evil = lwe.eval_probe(A_evil, pc.b, x)
    pf_evil, _ = D.prove_probe_delegated(pc, A_evil, x, ct_evil, key_bob, Transcript(b"e"), context=ctx)
    assert lwe.decrypt_score(S, ct_evil, prm) != int(wv @ x)             # the statement is false
    assert _rejects(lambda: D.verify_probe_delegated(pc, ct_evil, pf_evil, key_bob.com, Transcript(b"e"), ctx))
    assert _rejects(lambda: D.verify_probe_delegated(pc, ct_evil, pf_evil, key_bob, Transcript(b"e"), ctx))
    assert _rejects(lambda: D.verify_probe_delegated(pc, ct_evil, pf_evil, handle, Transcript(b"e"), ctx))
    assert _rejects(lambda: D.verify_delegation_setup(pc, None, key_bob.com))
    assert _rejects(lambda: D.verify_delegation_setup(pc, A_evil, key_bob.com))
    try:
        D.VerifiedDelegation(None, pc.seed, d, n, hash_b(pc.b), 4, 241, key_bob.com.m1, key_bob.com.root)
        raise AssertionError("a handle could be built directly")
    except TypeError:
        pass
    try:
        handle.root = key_bob.com.root
        raise AssertionError("a handle could be modified")
    except AttributeError:
        pass
    # 5. (S4) the handle is bound to the seed, (d, n), b and the PCS parameters
    pf_ok, _ = D.prove_probe_delegated(pc, A, x, ct, key, Transcript(b"h"), context=ctx)
    D.verify_probe_delegated(pc, ct, pf_ok, handle, Transcript(b"h"), ctx)
    pc_seed = lwe.ProbeCiphertext(seed=b"OTHER-seed", b=pc.b, d=d, n=n, delta_bits=30)   # same b
    pf_s, _ = D.prove_probe_delegated(pc_seed, A, x, ct, key, Transcript(b"s"))
    assert _rejects(lambda: vnc(pc_seed, ct, pf_s, handle, Transcript(b"s")))
    assert _rejects(lambda: D.verify_delegation_setup(pc_seed, None, key.com))
    pc_n = lwe.ProbeCiphertext(seed=pc.seed, b=pc.b, d=d, n=n - 1, delta_bits=30)
    assert _rejects(lambda: vnc(pc_n, ct, pf_ok, handle, Transcript(b"h")))
    assert handle.matches(pc) and not handle.matches(pc_seed) and not handle.matches(pc_n) \
        and not handle.matches(pc2)
    print("parameter / binding attacks (review 5, re-review S4): all rejected")


if __name__ == "__main__":
    if len(sys.argv) >= 3:
        # a 4th argument "lean" skips the second O(d*n) setup (different-matrix test)
        run(int(sys.argv[1]), int(sys.argv[2]),
            int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3] != "-" else None,
            other_matrix=not (len(sys.argv) > 4 and sys.argv[4] == "lean"))
    else:
        parameter_and_binding_attacks()
        run(48, 20)                 # non power-of-two d, tiny
        run(64, 31, m1=5)           # m1 = log2(N1): u = c orientation
        run(64, 31, m1=2)
        run(4096, 1024)
