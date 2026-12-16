"""GPU entry points for the prover (cupy), with an optional CUDA-kernel fast path.

Two modes, selected with ``use_kernels``:

* generic  - the unmodified core (lwe.eval_probe, probe.prove_probe,
  pooling.prove_pooled_claim) called on cupy arrays;
* kernels  - the same core functions, with their hot spots replaced by the
  hand-written kernels of zkprobe/cuda/kernels.py:
      homomorphic evaluation        -> matvec_t
      batched coefficient vector c  -> row_combine
      sumcheck round / fold         -> sumcheck_round_*, fold_*
      eq table (pooling)            -> eq_table

The kernel mode does NOT re-implement the protocol: it runs the core prover
with ``batch_columns`` / ``prove_product_sumcheck`` / ``eq_table`` (and the
small helpers ``e_powers`` -> host, ``mle_eval`` -> fold_ext) temporarily
swapped (module attributes, under a lock, restored on exit).  Every transcript
call except the ones inside the sumcheck loop is therefore the core's own
code, and extra keyword arguments (context=, n_tokens=, ...) pass straight
through.  The sumcheck loop below performs the same absorb/challenge sequence
as sumcheck.prove_product_sumcheck; tests/test_gpu.py checks that the proof
bytes are identical to the numpy prover's.

NOT thread safe with respect to other provers running in the same process
while a kernel-mode call is in progress (the swap is process wide).
"""
import contextlib
import threading

import numpy as np

from . import lwe, pooling, probe
from .field import to_np, from_int, dot, e_add, e_mul_base, e_from_base
from .mle import log2_exact

try:  # pragma: no cover - only on a GPU machine
    import cupy as cp
except Exception:  # pragma: no cover
    cp = None

_LOCK = threading.RLock()


def gpu_available():
    """(True, "") if cupy imports and a CUDA device is usable, else (False, reason)."""
    if cp is None:
        return False, "cupy is not installed"
    try:
        if cp.cuda.runtime.getDeviceCount() == 0:
            return False, "no CUDA device"
        cp.zeros(1, dtype=cp.uint64) + 1
    except Exception as exc:  # pragma: no cover
        return False, "CUDA unavailable (%s)" % (exc,)
    return True, ""


def _kernels():
    from .cuda import kernels
    return kernels


def to_device(a, dtype=None):
    """Host array -> C-contiguous cupy array (no-op if already on the device)."""
    return cp.ascontiguousarray(cp.asarray(a, dtype=dtype))


def synchronize():
    cp.cuda.get_current_stream().synchronize()


# ----------------------------------------------------------------------------
# kernel replacements for the core hot spots
# ----------------------------------------------------------------------------
def _batch_columns_k(A, b, g, chunk_rows=512):
    """Same result as probe.batch_columns, one row_combine launch."""
    if cp is None or not isinstance(A, cp.ndarray):
        return _ORIG["batch_columns"](A, b, g, chunk_rows)
    n = A.shape[1]
    g = cp.asarray(g)
    c = _kernels().row_combine(A, cp.ascontiguousarray(g[:n]))
    return e_add(c, e_mul_base(g[n][None, :], cp.asarray(b)))


def _eq_table_k(r, xp=None):
    if cp is None or not isinstance(r, cp.ndarray):
        return _ORIG["eq_table"](r, xp)
    return _kernels().eq_table(cp.ascontiguousarray(r))


def _sumcheck_k(f, g, claim, transcript, label="sumcheck"):
    """sumcheck.prove_product_sumcheck with kernel rounds and folds.  Same
    transcript calls in the same order, same return values."""
    if cp is None or not isinstance(g, cp.ndarray):
        return _ORIG["sumcheck"](f, g, claim, transcript, label=label)
    K = _kernels()
    k = log2_exact(g.shape[0])
    f_base = f.ndim == 1
    if f.shape[0] != g.shape[0]:
        raise ValueError("table length mismatch")
    f = cp.ascontiguousarray(f)
    g = cp.ascontiguousarray(g)
    transcript.absorb(label + "/k", k)
    transcript.absorb(label + "/claim", claim)
    msgs = np.zeros((k, 3, 2), dtype=np.uint64)
    rs = np.zeros((k, 2), dtype=np.uint64)
    for j in range(k):
        if f_base:
            msg = cp.asnumpy(K.sumcheck_round_base_ext(f, g))
        else:
            msg = cp.asnumpy(K.sumcheck_round_ext_ext(f, g))
        msgs[j] = msg
        transcript.absorb(label + "/round", msg)
        r_host = transcript.challenge_ext()
        rs[j] = r_host
        r = cp.asarray(r_host)
        f = K.fold_base(f, r) if f_base else K.fold_ext(f, r)
        f_base = False
        g = K.fold_ext(g, r)
    if f_base:  # k == 0
        f = e_from_base(f)
    return msgs, rs, to_np(f[0]), to_np(g[0])


def _e_powers_k(g, count):
    """Powers of gamma: a few thousand elements, far cheaper on the host
    (generic cupy pays ~100 kernel launches per extension multiplication)."""
    if cp is None or not isinstance(g, cp.ndarray):
        return _ORIG["e_powers"](g, count)
    return cp.asarray(_ORIG["e_powers"](cp.asnumpy(g), count))


def _mle_eval_k(v, r, base=None):
    """mle.mle_eval for an E table on the device, with fold_ext kernels
    (used by the verifier for c~(r))."""
    if (cp is None or not isinstance(v, cp.ndarray) or base is not False
            or v.shape[0] != (1 << r.shape[0])):
        return _ORIG["mle_eval"](v, r, base)
    K = _kernels()
    v = cp.ascontiguousarray(v)
    r = cp.ascontiguousarray(cp.asarray(r))
    for j in range(r.shape[0]):
        v = K.fold_ext(v, r[j])
    return v[0]


_ORIG = {
    "batch_columns": probe.batch_columns,
    "sumcheck": probe.prove_product_sumcheck,
    "eq_table": pooling.eq_table,
    "e_powers": probe.e_powers,
    "mle_eval": probe.mle_eval,
}


@contextlib.contextmanager
def _kernel_hooks():
    with _LOCK:
        saved = (probe.batch_columns, probe.prove_product_sumcheck,
                 probe.e_powers, probe.mle_eval,
                 pooling.eq_table, pooling.prove_product_sumcheck)
        probe.batch_columns = _batch_columns_k
        probe.prove_product_sumcheck = _sumcheck_k
        probe.e_powers = _e_powers_k
        probe.mle_eval = _mle_eval_k
        pooling.eq_table = _eq_table_k
        pooling.prove_product_sumcheck = _sumcheck_k
        try:
            yield
        finally:
            (probe.batch_columns, probe.prove_product_sumcheck,
             probe.e_powers, probe.mle_eval,
             pooling.eq_table, pooling.prove_product_sumcheck) = saved


# ----------------------------------------------------------------------------
# public entry points
# ----------------------------------------------------------------------------
def eval_probe_gpu(A, b, x_int, use_kernels=True, chunk_rows=4096):
    """lwe.eval_probe on the GPU.  Returns (a_out, b_out) as cupy arrays
    (uint64[n] and a 0-d uint64), equal to the numpy evaluator's output."""
    A = to_device(A)
    b = to_device(b)
    if not use_kernels:
        return lwe.eval_probe(A, b, cp.asarray(x_int), chunk_rows=chunk_rows)
    d = A.shape[0]
    x = cp.asarray(x_int).astype(cp.int64)
    if x.shape[0] != d:
        raise ValueError("x has length %d, expected %d" % (x.shape[0], d))
    xmax = int(to_np(abs(x).max())) if d else 0
    if xmax >= (1 << 17):  # same contract as lwe.eval_probe
        raise ValueError("activation magnitude too large for the limb evaluator")
    xf = from_int(x)
    return _kernels().matvec_t(A, xf), dot(xf, b)


def prove_probe_gpu(pc, A, x_int, ct_out, transcript, use_kernels=True, **kwargs):
    """probe.prove_probe with A and x on the GPU.  ``pc.b`` and ``ct_out`` may
    live on either side (the transcript always absorbs host bytes).  Extra
    keyword arguments are passed to probe.prove_probe unchanged."""
    A = to_device(A)
    x = cp.asarray(x_int)
    if use_kernels:
        with _kernel_hooks():
            return probe.prove_probe(pc, A, x, ct_out, transcript, **kwargs)
    return probe.prove_probe(pc, A, x, ct_out, transcript, **kwargs)


def verify_probe_gpu(pc, A, ct_out, proof, transcript, context, use_kernels=True, **kwargs):
    """probe.verify_probe with the O(d n) part (the vector c) on the GPU.  ``context``
    (the run's ProbeContext) is REQUIRED, as in probe.verify_probe."""
    A = to_device(A)
    if use_kernels:
        with _kernel_hooks():
            return probe.verify_probe(pc, A, ct_out, proof, transcript, context, **kwargs)
    return probe.verify_probe(pc, A, ct_out, proof, transcript, context, **kwargs)


def _verify_probe_gpu_nocontext(pc, A, ct_out, proof, transcript, use_kernels=True, **kwargs):
    """NOT A PUBLIC ENTRY POINT (tests / benchmarks): probe._verify_probe_nocontext on the
    GPU: no statement binding, no nonce, no integer-bound check."""
    A = to_device(A)
    if use_kernels:
        with _kernel_hooks():
            return probe._verify_probe_nocontext(pc, A, ct_out, proof, transcript, **kwargs)
    return probe._verify_probe_nocontext(pc, A, ct_out, proof, transcript, **kwargs)


def prove_pooled_claim_gpu(X, claim, transcript, use_kernels=True, **kwargs):
    """pooling.prove_pooled_claim with X on the GPU.  In kernel mode the eq
    table and the token sumcheck use the kernels; the per-token weighted sums
    f(t) = sum_i eq(r, i) X[t, i] stay on generic cupy (the core computes them
    inline)."""
    X = cp.asarray(X)
    if use_kernels:
        with _kernel_hooks():
            return pooling.prove_pooled_claim(X, claim, transcript, **kwargs)
    return pooling.prove_pooled_claim(X, claim, transcript, **kwargs)
