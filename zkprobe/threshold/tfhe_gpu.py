"""GPU port (CuPy + zkprobe.cuda kernels) of the sign bootstrap of tfhe.py.

eval_sign_gpu / eval_sign_batch_gpu return ciphertexts that are bit-identical to
tfhe.eval_sign on the same inputs and keys: every step is exact modular arithmetic on
canonical representatives, so only the order of evaluation points of the NTT differs.

NTT convention.  zkprobe.threshold._gl.NegacyclicNTT and zkprobe.cuda.kernels.ntt use
the same root psi = 7^((p-1)/(2N)); numpy returns the evaluations in bit-reversed
order, the CUDA kernel in natural order (slot j = value at psi^(2j+1)).  The
bootstrapping key (stored in the numpy order) is therefore re-indexed once on upload
(prepare_keys).  The permutation is CHECKED on one key row against
"numpy inverse transform, then GPU forward transform"; if the check fails the whole key
is re-transformed that way instead, so the GPU side is always self-consistent.

Layout.  A batch of B ciphertexts shares the n_s sequential CMux steps; step i does
  rotate (gather + sign fix-up) -> diff -> signed gadget decomposition (B, 2, L, N)
  -> forward NTT of B*2L rows -> products with the 2L x 2 key rows -> modular sum over
  the 2L rows -> inverse NTT of B*2 rows -> acc += result.
Steps 1-3 (scale, key switch, modulus switch) run on the CPU except the two exact int64
matrix products of the key switch, which run on the GPU.

Run "python -m zkprobe.threshold.tfhe_gpu" on a GPU machine for the benchmark.
"""
import time

import numpy as np

from . import _gl as gl
from . import tfhe
from ._gl import P
from .params import SignParams

_P = np.uint64(P)
_HALF = np.uint64(gl.HALF_P)
_M32 = np.uint64(0xFFFFFFFF)
_S32 = np.uint64(32)

_KEY_CACHE = {}


def gpu_available() -> bool:
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def _bit_reverse(N):
    bits = N.bit_length() - 1
    idx = np.arange(N)
    out = np.zeros(N, dtype=np.int64)
    for k in range(bits):
        out |= ((idx >> k) & 1) << (bits - 1 - k)
    return out


class GpuEvalKeys:
    """Evaluation keys on the current CUDA device (BSK in the GPU NTT ordering)."""

    def __init__(self, evk):
        import cupy as cp
        from ..cuda import kernels
        params = evk.params
        N = params.N
        ntt = gl.NegacyclicNTT(N)
        row = np.ascontiguousarray(evk.bsk[0, :, 0, :])                 # (2L, N), numpy order
        want = kernels.ntt(cp.asarray(ntt.inv(row)))                     # GPU order
        perm = _bit_reverse(N)
        self.ordering = "bit-reversal permutation"
        if bool((cp.asarray(row[:, perm]) == want).all()):
            self.bsk = cp.ascontiguousarray(cp.asarray(evk.bsk)[..., cp.asarray(perm)])
        else:                                                           # generic, slower path
            self.ordering = "re-transformed (numpy inverse, GPU forward)"
            n_s = evk.bsk.shape[0]
            self.bsk = cp.empty(evk.bsk.shape, dtype=cp.uint64)
            for i in range(n_s):
                coef = ntt.inv(evk.bsk[i].reshape(-1, N))
                self.bsk[i] = kernels.ntt(cp.asarray(coef)).reshape(evk.bsk[i].shape)
        self.ksk_lo = cp.asarray(evk.ksk_lo)
        self.ksk_hi = cp.asarray(evk.ksk_hi)
        self.params = params


def prepare_keys(evk) -> GpuEvalKeys:
    """Upload (once per EvalKeys object) the keys to the GPU."""
    hit = _KEY_CACHE.get(id(evk))
    if hit is not None and hit[0] is evk:
        return hit[1]
    gk = GpuEvalKeys(evk)
    _KEY_CACHE.clear()
    _KEY_CACHE[id(evk)] = (evk, gk)
    return gk


# ----------------------------------------------------------------------------- steps 1-3

def prepare_small_batch(cts, evk, gk, params: SignParams, score_max: int):
    """Steps 1-3 for a batch. Returns (a_tilde int64[B, n_s], b_tilde list of int)."""
    import cupy as cp
    scaled = [tfhe.scale_and_shift(ct, params, score_max)[0] for ct in cts]
    A = np.stack([s.a for s in scaled])                                  # (B, n)
    d = tfhe.signed_decompose(A, params.ks_base_log2, params.ks_levels)  # (B, n, Lk)
    dg = cp.asarray(d.reshape(len(cts), -1))
    # exact int64 sums (same bound as tfhe.key_switch)
    lo = cp.asnumpy(dg @ gk.ksk_lo)
    hi = cp.asnumpy(dg @ gk.ksk_hi)
    acc = gl.signed_combo(lo, hi)                                        # (B, n_s + 1)
    a_t = np.empty((len(cts), params.n_s), dtype=np.int64)
    b_t = []
    for k, s in enumerate(scaled):
        sw = tfhe.LweCt(gl.neg(acc[k, :-1]), np.uint64((int(s.b) - int(acc[k, -1])) % P))
        a_t[k], b = tfhe.mod_switch(sw, params.N)
        b_t.append(b)
    return a_t, b_t


# ----------------------------------------------------------------------------- step 4

def _tick(prof, name, t0):
    if prof is None:
        return t0
    import cupy as cp
    cp.cuda.get_current_stream().synchronize()
    t1 = time.perf_counter()
    prof[name] = prof.get(name, 0.0) + (t1 - t0)
    return t1


def blind_rotate_batch(a_t, b_t, gk: GpuEvalKeys, prof=None):
    """Step 4 for a batch: returns the accumulators as a cupy uint64[B, 2, N] array."""
    import cupy as cp
    from ..cuda import kernels
    params = gk.params
    N, L, n_s = params.N, params.bsk_levels, params.n_s
    Bg = params.bsk_base_log2
    B = len(b_t)
    tv = np.full(N, params.out_value, dtype=np.uint64)
    acc0 = np.zeros((B, 2, N), dtype=np.uint64)
    for k in range(B):
        acc0[k, 1] = gl.negacyclic_rotate(tv, -int(b_t[k]))
    acc = cp.asarray(acc0)
    a_gpu = cp.asarray(np.ascontiguousarray(a_t.T))                      # (n_s, B) int64
    active = np.any(a_t != 0, axis=0)
    j = cp.arange(N, dtype=cp.int64)[None, :]
    mask = np.int64((1 << Bg) - 1)
    half = np.int64(1 << (Bg - 1))
    assert 0 < Bg * (L - 1) < 63
    offset = np.uint64(sum((1 << (Bg - 1)) << (Bg * l) for l in range(L - 1)))
    shifts = cp.asarray(np.arange(L - 1, dtype=np.int64) * Bg).reshape(1, 1, L - 1, 1)
    top_shift = np.int64(Bg * (L - 1))
    wrap_fix = np.int64(1 << (64 - Bg * (L - 1)))
    two32 = cp.full((B, 2, N), 1 << 32, dtype=cp.uint64)
    shape4 = (B, 2 * L, 2, N)
    t0 = time.perf_counter()
    for i in range(n_s):
        if not active[i]:
            continue                                                     # X^0*acc - acc = 0
        # --- X^{a_i} * acc - acc (per-row monomial rotation: gather + sign fix-up)
        idx = (j - a_gpu[i][:, None]) & np.int64(2 * N - 1)              # (B, N)
        src = cp.broadcast_to((idx & np.int64(N - 1))[:, None, :], acc.shape)
        flip = (idx >= N)[:, None, :]
        rot = cp.take_along_axis(acc, src, axis=2)
        rot = cp.where(flip & (rot != 0), _P - rot, rot)
        diff = kernels.sub_base(rot, acc)
        t0 = _tick(prof, "rotate+diff", t0)
        # --- exact signed gadget decomposition, digits as field elements (B, 2, L, N)
        # closed form of tfhe.signed_decompose: the balanced digits of v are the plain
        # base-B digits of u = v + sum_l (B/2) B^l minus B/2 (unique expansion); the add
        # wraps modulo 2^64 for v close to p/2, which only affects the top digit.
        v = cp.where(diff > _HALF, diff - _P, diff)                      # two's complement
        u = (v + offset).view(cp.int64)
        low = ((u[:, :, None, :] >> shifts) & mask) - half               # (B, 2, L-1, N)
        lowu = low.view(cp.uint64)
        dig = cp.empty((B, 2, L, N), dtype=cp.uint64)
        dig[:, :, :L - 1, :] = cp.where(low < 0, lowu + _P, lowu)
        top = u >> top_shift
        top = cp.where((v.view(cp.int64) >= 0) & (u < 0), top + wrap_fix, top)
        topu = top.view(cp.uint64)
        dig[:, :, L - 1, :] = cp.where(top < 0, topu + _P, topu)
        t0 = _tick(prof, "decompose", t0)
        dhat = kernels.ntt(dig.reshape(B * 2 * L, N)).reshape(B, 2 * L, 1, N)
        t0 = _tick(prof, "forward NTT", t0)
        prod = kernels.mul_base(cp.broadcast_to(dhat, shape4),
                                cp.broadcast_to(gk.bsk[i][None], shape4))
        t0 = _tick(prof, "key products", t0)
        # modular sum over the 2L rows: limb sums are < 2L * 2^32 < p, already canonical
        lo = (prod & _M32).sum(axis=1, dtype=cp.uint64)
        hi = (prod >> _S32).sum(axis=1, dtype=cp.uint64)
        s = kernels.add_base(lo, kernels.mul_base(hi, two32))            # (B, 2, N)
        t0 = _tick(prof, "row sum", t0)
        res = kernels.intt(s.reshape(B * 2, N)).reshape(B, 2, N)
        acc = kernels.add_base(acc, res)
        t0 = _tick(prof, "inverse NTT+add", t0)
    return acc


# ----------------------------------------------------------------------------- API

def eval_sign_batch_gpu(cts, evk, params: SignParams, score_max: int, prof=None):
    """Bob, on the GPU: list of LWE(Delta*s + e) -> list of LweCt(+-p/8), bit-identical
    to [tfhe.eval_sign(ct, evk, params, score_max) for ct in cts].

    prof: optional dict; when given, per-phase wall times (with stream synchronisation
    after each phase, which slows the run a little) are accumulated into it."""
    import cupy as cp
    cts = [tfhe._ct(ct) for ct in cts]
    if not cts:
        return []
    gk = prepare_keys(evk)
    t0 = time.perf_counter()
    a_t, b_t = prepare_small_batch(cts, evk, gk, params, score_max)
    t0 = _tick(prof, "steps 1-3 (scale, key switch, mod switch)", t0)
    acc = cp.asnumpy(blind_rotate_batch(a_t, b_t, gk, prof))             # synchronises
    return [tfhe.sample_extract(acc[k]) for k in range(len(cts))]


def eval_sign_gpu(ct, evk, params: SignParams, score_max: int):
    """Single-ciphertext version of eval_sign_batch_gpu."""
    return eval_sign_batch_gpu([ct], evk, params, score_max)[0]


# ----------------------------------------------------------------------------- benchmark

def encrypt_score(S_big, score, params: SignParams, rng, noise=1 << 20):
    """Test helper: LWE(Delta*score + e) under the ternary key S_big."""
    a = gl.uniform(rng, (params.n,))
    e = int(rng.integers(-noise, noise + 1))
    b = (int(tfhe._dot_small(a, S_big)) + params.delta * int(score) + e) % P
    return tfhe.LweCt(a, np.uint64(b))


def _bench(batches=(1, 16, 64, 256, 1024), score_max=1 << 20):
    import cupy as cp
    rng = np.random.default_rng(2026)
    params = SignParams()
    S_big = rng.integers(-1, 2, size=params.n, dtype=np.int8)
    t = time.perf_counter()
    key, evk = tfhe.keygen(S_big, params, rng)
    print(f"keygen (numpy): {time.perf_counter() - t:.2f} s")
    scores = rng.integers(-score_max // 2, score_max // 2, size=max(batches))
    scores[np.abs(scores) < score_max // 16] += score_max // 8
    cts = [encrypt_score(S_big, int(s), params, rng) for s in scores]
    t = time.perf_counter()
    gk = prepare_keys(evk)
    cp.cuda.get_current_stream().synchronize()
    print(f"key upload: {time.perf_counter() - t:.2f} s, BSK ordering: {gk.ordering}")
    n_cpu = 3
    t = time.perf_counter()
    ref = [tfhe.eval_sign(ct, evk, params, score_max) for ct in cts[:n_cpu]]
    cpu = (time.perf_counter() - t) / n_cpu
    print(f"numpy eval_sign: {cpu:.3f} s per bootstrap (1 core, mean of {n_cpu})")
    eval_sign_batch_gpu(cts[:2], evk, params, score_max)                 # warm-up / compile
    print("| batch | GPU total (s) | GPU per bootstrap (ms) | speed-up vs numpy | identical / bits ok |")
    print("|---|---|---|---|---|")
    for B in batches:
        best = None
        for _ in range(2):
            cp.cuda.get_current_stream().synchronize()
            t = time.perf_counter()
            out = eval_sign_batch_gpu(cts[:B], evk, params, score_max)   # ends with a download
            cp.cuda.get_current_stream().synchronize()
            dt = time.perf_counter() - t
            best = dt if best is None else min(best, dt)
        same = all(np.array_equal(o.a, r.a) and o.b == r.b for o, r in zip(out, ref))
        bits = all(tfhe.decrypt_bit(key, o) == int(s >= 0) for o, s in zip(out, scores[:B]))
        print(f"| {B} | {best:.3f} | {1e3 * best / B:.2f} | {cpu / (best / B):.1f}x | "
              f"{same} (first {min(B, n_cpu)}) / {bits} |")
    for B in (1, 256):
        if B > max(batches):
            continue
        prof = {}
        t = time.perf_counter()
        eval_sign_batch_gpu(cts[:B], evk, params, score_max, prof=prof)
        tot = time.perf_counter() - t
        prof["other (download, sample extract)"] = tot - sum(prof.values())
        print(f"profile, batch {B} (synchronised after each phase, total {tot:.3f} s):")
        for name, v in prof.items():
            print(f"  {name}: {v:.3f} s ({100 * v / tot:.0f}%)")
    pool = cp.get_default_memory_pool()
    print(f"cupy pool: {pool.total_bytes() / 2**30:.2f} GiB")


if __name__ == "__main__":
    _bench()
