"""Serial tests including variable-size table groups and padded traces."""
from fri_host import P, random, run_host
import numpy as np

from zkprobe.pbsproof_c import hooks
from zkprobe.threshold import _gl


def check(call):
    same = np.testing.assert_array_equal
    for n in (2, 14, 514, 2046):
        q, h, z = random((n, 2)), random((n, 2)), random((2, 2))
        f, g = random(n), random((n, 2))
        params = np.zeros(5+6*64, np.uint64)
        params[:5] = q.ctypes.data, 0, n//2, 2, 2
        params[11:17] = g.ctypes.data, 0, 0, 1, 0, 0
        out = np.zeros((5, 2), np.uint64)
        for deg in (2, 3, 4):
            idx = (0, 1, 0)[:deg-1]
            params[5:11] = (f.ctypes.data, g.ctypes.data if deg >= 3 else 0,
                             f.ctypes.data if deg == 4 else 0, 10 if deg >= 3 else 8, *z[0])
            call("terms", params, deg, n//2, out)
            same(out[:deg+1], hooks.round_eq_terms([f, g], q, [(z[0], idx), (None, (1,))], deg))
        desc = np.zeros((120, 4), np.uint64)
        a, b = np.empty((n//2, 2), np.uint64), np.empty((n//2, 2), np.uint64)
        for ext, (t, y) in enumerate(((f, a), (g, b))):
            desc[ext] = t.ctypes.data, y.ctypes.data, n//2, ext
            call("logup", q, h, t, ext, z, n//2, out)
            same(out[:4], hooks.logup_round(q, h, t, *z))
        call("tables", desc, 2, 3, z)
        same([a, b], hooks.fold_tables([f, g], z[0]))
        d = np.concatenate([f, np.array([0, 1, P-1, P-128, 128], np.uint64)])
        y = np.empty((len(d), 2), np.uint64)
        for alpha in (z[0], np.array([1, 0], np.uint64)):
            call("inverse", d, y, len(d), alpha)
            for (x, v), digit in zip(y.tolist(), d.tolist()):
                u, w = (int(alpha[0])-digit) % P, int(alpha[1])
                t = pow((u*u-7*w*w) % P, P-2, P)
                assert (x, v) == (u*t % P, -w*t % P)
        counts = np.zeros(512, np.uint64)
        call("counts", d, counts, len(d), 256)
        same(counts, hooks.digit_counts(d, 8))
        y = np.empty((2*n, 2), np.uint64)
        call("tensor", z, q, y, n, 2*n)
        same(y, hooks.tensor_ext(z, q))

    def witness(params, bsk, a, b, xp):
        N, n, L = params.N, params.n_s, params.bsk_levels
        count, m, lp = len(a), max(2, hooks._np2(n)), hooks._np2(L)
        t = _gl.NegacyclicNTT(N)
        tw = np.concatenate([t.twist, t.untwist, t.w[N//2], t.w_inv[N//2]])
        exp = np.zeros((count, 2*m), np.uint64)
        exp[:, :n] = a
        exp[:, m] = (-np.asarray(b)) % (2*N)
        D = np.zeros((count, m, 2, lp, N), np.uint64)
        ACC = np.zeros((count, 2*m, 2, N), np.uint64)
        mono = np.empty((count, 2*m, N), np.uint64)
        call("witness", exp, np.ascontiguousarray(bsk), tw, D, ACC, mono, count, N, n, m,
             L, lp, params.bsk_base_log2, params.out_value)
        return D, ACC, mono

    hooks.check_hook("witness_tables", witness, witness_cases=[
        (64, 5, 13, 5, 3), (128, 1, 16, 4, 1), (1024, 3, 8, 8, 2)])
    print("Blind-rotation serial kernels OK")


if __name__ == "__main__":
    run_host("sc", check)
