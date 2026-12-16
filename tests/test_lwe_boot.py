"""Small plain-LWE bootstraps, with an optional full-ciphertext CUDA check."""
from dataclasses import replace
import unittest

import numpy as np

from zkprobe.threshold import _gl as gl, lwe_boot as plain, tfhe, tfhe_gpu


def toy(name="lwe1024"):
    return replace(plain.PRESETS[name], n=16, n_s=24, N=32, n_acc=9)


BOUND = 1 << 20


def samples(p, count):
    rng = np.random.default_rng(73)
    secret = rng.integers(-1, 2, p.n, dtype=np.int8)
    key, evk = plain.keygen(secret, p, rng)
    scores = rng.integers(BOUND // 4, 3 * BOUND // 4, count) * rng.choice([-1, 1], count)
    cts = [tfhe_gpu.encrypt_score(secret, s, p, rng) for s in scores]
    return secret, key, evk, scores, cts


class TestLweBoot(unittest.TestCase):
    def test_sign_and_noise(self):
        for name in plain.PRESETS:
            p = toy(name)
            secret, key, evk, scores, cts = samples(p, 96)
            # Same small key and KSK to ensure exactly the same switched inputs.
            rng = np.random.default_rng(73)
            rng.integers(-1, 2, p.n, dtype=np.int8)
            ring_key, ring = tfhe.keygen(secret, p, rng)
            np.testing.assert_array_equal(ring_key.s_small, key.s_small)
            ring.ksk_lo, ring.ksk_hi = evk.ksk_lo, evk.ksk_hi
            noise = []
            for score, ct in zip(scores, cts):
                out = plain.eval_sign(ct, evk, p, BOUND)
                bit = tfhe.decrypt_bit(key, out)
                self.assertEqual(bit, score >= 0)
                ref = tfhe.eval_sign(ct, ring, p, BOUND)
                self.assertEqual(bit, tfhe.decrypt_bit(ring_key, ref))
                noise.append(tfhe.decrypt_phase(key, out) - (2*bit-1)*p.out_value)
            sigma = plain.noise_model(p)["sigma_br"]
            self.assertTrue(0.5 < np.std(noise)/sigma < 1.5)
            self.assertLess(max(map(abs, noise)), 6*sigma)

    def test_external_product(self):
        rng = np.random.default_rng(1)
        for name in plain.PRESETS:
            p = toy(name)
            matrix = gl.uniform(rng, (p.rows, p.width))
            diff = gl.uniform(rng, (p.T, p.width))
            diff[0, :5] = [0, 1, gl.P//2, gl.P//2+1, gl.P-1]
            digits = tfhe.signed_decompose(diff, p.bsk_base_log2, p.bsk_levels)
            want = digits.reshape(p.T, -1).astype(object) @ matrix.astype(object)
            np.testing.assert_array_equal(plain.external_product(matrix, diff, p), want % gl.P)

    def test_full_parameters(self):
        for p in plain.PRESETS.values():
            self.assertEqual((p.n, p.n_s, p.T), (2560, 1024, 2048))
            self.assertLess(plain.noise_model(p)["log2_br_failure"], -128)

    def test_switched_boundaries(self):
        p = toy()
        _, key, evk, _, _ = samples(p, 0)
        a = np.resize([0, 1, p.T-1, p.T, 2*p.T-1], p.n_s)
        for m in (0, p.T-1, p.T, 2*p.T-1):
            b = (m + a @ key.s_small) % (2*p.T)
            row = plain.blind_rotate(a, b, evk)[0]
            self.assertEqual(tfhe.decrypt_bit(key, (row[:-1], row[-1])), m < p.T)

    @unittest.skipUnless(tfhe_gpu.gpu_available(), "requires CuPy and CUDA")
    def test_gpu_exact(self):
        from zkprobe.threshold import lwe_boot_gpu as gpu
        for name in plain.PRESETS:
            # Enough rows to require three limbs for 16-bit digits.
            p = replace(toy(name), n_acc=32)
            _, key, evk, scores, cts = samples(p, 5)
            outs = gpu.eval_sign_batch_gpu(cts, evk, p, BOUND)
            for ct, out in zip(cts, outs):
                ref = plain.eval_sign(ct, evk, p, BOUND)
                np.testing.assert_array_equal(out.a, ref.a)
                self.assertEqual(out.b, ref.b)
            matrices = gpu.BenchmarkMatrices(key, 45)
            generated = [matrices(i) for i in range(p.n_s)]
            outs = gpu.eval_sign_batch_gpu(cts, evk, p, BOUND, generated.__getitem__)
            for ct, score, out in zip(cts, scores, outs):
                ref = plain.eval_sign(ct, evk, p, BOUND, lambda i: generated[i].get())
                np.testing.assert_array_equal(out.a, ref.a)
                self.assertEqual(out.b, ref.b)
                self.assertEqual(tfhe.decrypt_bit(key, out), score >= 0)


if __name__ == "__main__":
    unittest.main()
