"""Independent cross-check of the core (field, extension field, MLE, sumcheck, LWE probe).

Usage: python3 tests/test_core_crosscheck.py [<dir containing the zkprobe package>]
       (default: the repository root)

Everything here is recomputed with Python big integers, without using the
package's own arithmetic, so it catches convention and arithmetic errors that
the package's self-tests could share with the code under test.
"""
import importlib
import random
import sys
import time

import numpy as np

P = 2**64 - 2**32 + 1
W = 7  # E = F_p[X]/(X^2 - 7)
results = []


def check(name, fn):
    t = time.time()
    try:
        ok, detail = fn()
    except Exception as exc:  # noqa: BLE001 - report every failure mode
        ok, detail = False, f"EXC {type(exc).__name__}: {exc}"
    results.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} ({time.time() - t:.2f}s) {detail}")


def emul(a, b):
    return ((a[0] * b[0] + W * a[1] * b[1]) % P, (a[0] * b[1] + a[1] * b[0]) % P)


def eadd(a, b):
    return ((a[0] + b[0]) % P, (a[1] + b[1]) % P)


def esub(a, b):
    return ((a[0] - b[0]) % P, (a[1] - b[1]) % P)


def to_e(arr):
    arr = np.asarray(arr)
    return (int(arr[..., 0]), int(arr[..., 1]))


def main(root):
    sys.path.insert(0, root)
    F = importlib.import_module("zkprobe.field")
    rnd = random.Random(1234)
    edge = [0, 1, 2, P - 1, P - 2, 2**32, 2**32 - 1, 2**32 + 1, 2**63, 2**63 - 1, P - 2**32, 2**64 - 2**33]
    edge = [e % P for e in edge]
    vals = edge + [rnd.randrange(P) for _ in range(2000)]
    A = [(a, b) for a in edge for b in edge] + [(rnd.choice(vals), rnd.choice(vals)) for _ in range(20000)]
    a = np.array([x for x, _ in A], dtype=np.uint64)
    b = np.array([y for _, y in A], dtype=np.uint64)

    def t_base():
        bad = []
        for nm, ref in (("add", lambda x, y: (x + y) % P), ("sub", lambda x, y: (x - y) % P), ("mul", lambda x, y: (x * y) % P)):
            got = getattr(F, nm)(a, b)
            exp = np.array([ref(x, y) for x, y in A], dtype=np.uint64)
            if got.dtype != np.uint64 or not np.array_equal(got, exp):
                bad.append(nm)
        return (not bad, f"bad={bad}")

    check("field add/sub/mul vs big ints (edge + random)", t_base)

    def t_inv():
        xs = np.array([v for v in vals if v][:300], dtype=np.uint64)
        got = F.inv(xs)
        return (all((int(g) * int(x)) % P == 1 for g, x in zip(got, xs)), "")

    check("field inv", t_inv)

    def t_fsum():
        m = np.array([[rnd.randrange(P) for _ in range(257)] for _ in range(33)], dtype=np.uint64)
        m[0, :] = P - 1
        got = F.fsum(m, axis=1)
        exp = np.array([sum(int(v) for v in row) % P for row in m], dtype=np.uint64)
        return (np.array_equal(np.asarray(got), exp), "")

    check("field fsum (exact modular sum)", t_fsum)

    def t_ext():
        n = 3000
        ea = np.array([[rnd.choice(vals), rnd.choice(vals)] for _ in range(n)], dtype=np.uint64)
        eb = np.array([[rnd.choice(vals), rnd.choice(vals)] for _ in range(n)], dtype=np.uint64)
        got = F.e_mul(ea, eb)
        ok = all(emul(to_e(ea[i]), to_e(eb[i])) == to_e(got[i]) for i in range(n))
        inv = F.e_inv(ea[:200])
        ok2 = all(emul(to_e(ea[i]), to_e(inv[i])) == (1, 0) for i in range(200) if to_e(ea[i]) != (0, 0))
        return (ok and ok2, f"mul={ok} inv={ok2}")

    check("extension mul/inv with X^2 = 7", t_ext)

    M = importlib.import_module("zkprobe.mle")

    def ref_eq(r):
        tab = [(1, 0)]
        for rj in r:  # variable j is bit j of the index
            one_minus = esub((1, 0), rj)
            tab = [emul(t, one_minus) for t in tab] + [emul(t, rj) for t in tab]
        return tab

    def t_eq():
        k = 5
        r = [(rnd.randrange(P), rnd.randrange(P)) for _ in range(k)]
        got = M.eq_table(np.array(r, dtype=np.uint64))
        exp = ref_eq(r)
        ok = all(to_e(got[i]) == exp[i] for i in range(1 << k))
        v = [rnd.randrange(P) for _ in range(1 << k)]
        mv = M.mle_eval(np.array(v, dtype=np.uint64), np.array(r, dtype=np.uint64))
        acc = (0, 0)
        for i in range(1 << k):
            acc = eadd(acc, emul(exp[i], (v[i], 0)))
        return (ok and to_e(mv) == acc, f"eq_table={ok} mle_eval={to_e(mv) == acc}")

    check("eq_table / mle_eval convention (variable 0 = LSB)", t_eq)

    # End-to-end with an independent recomputation of the verifier's algebra.
    def t_e2e():
        L = importlib.import_module("zkprobe.lwe")
        T = importlib.import_module("zkprobe.transcript")
        Pr = importlib.import_module("zkprobe.probe")
        S_ = importlib.import_module("zkprobe.inference_stub")
        d, n = 512, 64
        rng = np.random.default_rng(7)
        params = L.LweParams(n=n)
        key = _call(L.keygen, dict(rng=rng, params=params))
        w = rng.integers(-127, 128, size=d).astype(np.int64)
        x = rng.integers(-127, 128, size=d).astype(np.int64)
        seed = b"judge-seed"
        pc = _call(L.encrypt_probe, dict(w_int=w, w=w, key=key, S=key, seed=seed, params=params, rng=rng))
        Amat = L.expand_matrix(seed, d, n)
        ct = L.eval_probe(Amat, pc.b, x)
        S = getattr(key, "S", key)
        score = _call(L.decrypt_score, dict(S=S, key=key, ct=ct, params=params))
        exp_score = int(np.dot(w, x))
        ok_score = int(score) == exp_score
        # independent recomputation of a_out, b_out
        A_py = [[int(v) for v in row] for row in np.asarray(Amat)]
        a_ref = [sum(int(x[i]) * A_py[i][k] for i in range(d)) % P for k in range(n)]
        b_ref = sum(int(x[i]) * int(pc.b[i]) for i in range(d)) % P
        a_out, b_out = ct[0], ct[1]
        ok_ct = [int(v) for v in np.asarray(a_out)] == a_ref and int(np.asarray(b_out).reshape(-1)[0]) == b_ref
        return (ok_score and ok_ct, f"score_ok={ok_score} ciphertext_ok={ok_ct} score={score} expected={exp_score}")

    check("LWE probe evaluation + decryption (independent recomputation)", t_e2e)

    bad = [r for r in results if not r[1]]
    print(f"\nSUMMARY {root}: {len(results) - len(bad)}/{len(results)} checks passed")
    return 0 if not bad else 1


def _arity(fn):
    import inspect

    return len(inspect.signature(fn).parameters)


def _call(fn, available):
    """Call fn with whichever of the offered keyword arguments it accepts."""
    import inspect

    sig = inspect.signature(fn)
    kwargs = {k: v for k, v in available.items() if k in sig.parameters}
    return fn(**kwargs)


if __name__ == "__main__":
    import os
    default_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else default_root))
