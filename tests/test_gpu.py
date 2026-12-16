"""GPU prover tests: skipped cleanly without cupy + a CUDA device.

On a GPU machine:  PYTHONPATH=. python3 tests/test_gpu.py
Checks, for one size (d = 4096, n = 1024, T = 64 pooled tokens), that the
generic-cupy prover and the kernel prover output exactly the proof bytes of
the numpy prover, and that the numpy verifier accepts the GPU proofs.
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from zkprobe import gpu, lwe, pooling  # noqa: E402
from zkprobe.field import P, to_np  # noqa: E402
from zkprobe.probe import prove_probe, verify_probe, _verify_probe_nocontext  # noqa: E402
from zkprobe.transcript import Transcript  # noqa: E402

OK, REASON = gpu.gpu_available()
D, N, T = 4096, 1024, 64


@unittest.skipUnless(OK, REASON)
class GpuProverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(2026)
        cls.A = rng.integers(0, P, size=(D, N), dtype=np.uint64)
        b = rng.integers(0, P, size=D, dtype=np.uint64)
        cls.pc = lwe.ProbeCiphertext(seed=b"gpu-test", b=b, d=D, n=N, delta_bits=30)
        cls.X = rng.integers(-128, 128, size=(T, D)).astype(np.int64)
        cls.x = pooling.pool_sum(cls.X)
        # numpy reference
        cls.ct = lwe.eval_probe(cls.A, b, cls.x)
        tp = Transcript(b"gpu")
        cls.proof, cls.claim = prove_probe(cls.pc, cls.A, cls.x, cls.ct, tp)
        cls.pproof, cls.pclaim = pooling.prove_pooled_claim(cls.X, cls.claim, tp)
        cls.A_dev = gpu.to_device(cls.A)

    def _run(self, use_kernels):
        ct = gpu.eval_probe_gpu(self.A_dev, self.pc.b, self.x, use_kernels=use_kernels)
        np.testing.assert_array_equal(to_np(ct[0]), self.ct[0])
        self.assertEqual(int(to_np(ct[1])), int(self.ct[1]))
        tp = Transcript(b"gpu")
        proof, claim = gpu.prove_probe_gpu(self.pc, self.A_dev, self.x, ct, tp,
                                           use_kernels=use_kernels)
        pproof, pclaim = gpu.prove_pooled_claim_gpu(self.X, claim, tp,
                                                    use_kernels=use_kernels)
        # byte-identical to the numpy prover
        self.assertEqual(proof.to_bytes(), self.proof.to_bytes())
        self.assertEqual(claim.to_bytes(), self.claim.to_bytes())
        self.assertEqual(pproof.to_bytes(), self.pproof.to_bytes())
        self.assertEqual(pclaim.to_bytes(), self.pclaim.to_bytes())
        # numpy verifier (host A, host ciphertext) accepts the GPU proof
        ct_host = (to_np(ct[0]), to_np(ct[1]))
        tv = Transcript(b"gpu")
        # (context-free entry points: this test compares prover bytes, it is not a run)
        c1 = _verify_probe_nocontext(self.pc, self.A, ct_host, proof, tv)
        c2 = pooling.verify_pooled_claim(T, D, c1, pproof, tv, n_tokens=T)
        self.assertEqual(c2.to_bytes(), pclaim.to_bytes())
        # GPU verifier accepts it too and returns the same claim
        tv = Transcript(b"gpu")
        c3 = gpu._verify_probe_gpu_nocontext(self.pc, self.A_dev, ct, proof, tv,
                                             use_kernels=use_kernels)
        self.assertEqual(c3.to_bytes(), claim.to_bytes())

    def test_generic_cupy(self):
        self._run(False)

    def test_kernels(self):
        self._run(True)

    def test_hooks_restored(self):
        from zkprobe import probe, sumcheck, mle
        self._run(True)
        self.assertIs(probe.prove_product_sumcheck, sumcheck.prove_product_sumcheck)
        self.assertIs(pooling.prove_product_sumcheck, sumcheck.prove_product_sumcheck)
        self.assertIs(pooling.eq_table, mle.eq_table)

    def test_no_pooling(self):
        """Single-token case (x used directly), both GPU modes."""
        rng = np.random.default_rng(7)
        x = rng.integers(-128, 128, size=D).astype(np.int64)
        ct = lwe.eval_probe(self.A, self.pc.b, x)
        ref, _ = prove_probe(self.pc, self.A, x, ct, Transcript(b"np"))
        for use_kernels in (False, True):
            ctg = gpu.eval_probe_gpu(self.A_dev, self.pc.b, x, use_kernels=use_kernels)
            np.testing.assert_array_equal(to_np(ctg[0]), ct[0])
            proof, _ = gpu.prove_probe_gpu(self.pc, self.A_dev, x, ctg, Transcript(b"np"),
                                           use_kernels=use_kernels)
            self.assertEqual(proof.to_bytes(), ref.to_bytes())
            _verify_probe_nocontext(self.pc, self.A, ct, proof, Transcript(b"np"))

    def test_context_and_masked_pooling(self):
        """Keyword arguments of the core (context=, n_tokens=) pass through
        both GPU modes and give the numpy prover's bytes."""
        try:
            from zkprobe.probe import ProbeContext
        except ImportError:
            self.skipTest("core has no ProbeContext")
        rng = np.random.default_rng(11)
        rows, n_tok = 32, 20
        X = rng.integers(-128, 128, size=(rows, D)).astype(np.int64)
        x = pooling.pool_sum(X, n_tokens=n_tok)
        prm = lwe.LweParams(n=N, delta_bits=30)
        ctx = ProbeContext.build(self.pc, prm, nonce=b"gpu-test-nonce-0123", T=n_tok,
                                 T_max=rows, pooling="sum")
        ct = lwe.eval_probe(self.A, self.pc.b, x)
        tp = Transcript(b"ctx")
        ref, claim = prove_probe(self.pc, self.A, x, ct, tp, context=ctx)
        pref, _ = pooling.prove_pooled_claim(X, claim, tp, n_tokens=n_tok)
        for use_kernels in (False, True):
            ctg = gpu.eval_probe_gpu(self.A_dev, self.pc.b, x, use_kernels=use_kernels)
            tp = Transcript(b"ctx")
            proof, cl = gpu.prove_probe_gpu(self.pc, self.A_dev, x, ctg, tp,
                                            use_kernels=use_kernels, context=ctx)
            pproof, _ = gpu.prove_pooled_claim_gpu(X, cl, tp, use_kernels=use_kernels,
                                                   n_tokens=n_tok)
            self.assertEqual(proof.to_bytes(), ref.to_bytes())
            self.assertEqual(pproof.to_bytes(), pref.to_bytes())
            tv = Transcript(b"ctx")
            c1 = verify_probe(self.pc, self.A, ct, proof, tv, ctx)
            pooling.verify_pooled_claim(rows, D, c1, pproof, tv, n_tokens=n_tok)
            # the GPU verifier with the (required) context returns the same claim
            c1g = gpu.verify_probe_gpu(self.pc, self.A_dev, ctg, proof, Transcript(b"ctx"), ctx,
                                       use_kernels=use_kernels)
            self.assertEqual(c1g.to_bytes(), c1.to_bytes())


if __name__ == "__main__":
    unittest.main(verbosity=2)
