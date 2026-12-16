"""Check the CUDA Ligero commitment on a GPU and print wall-clock timings."""
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from zkprobe.cuda import pcs_gpu
from zkprobe.pcs import ligero

if __package__:
    from .test_kernels_gpu import cp, random_array, reason
else:
    from test_kernels_gpu import cp, random_array, reason


@unittest.skipIf(cp is None, reason)
class PCSTests(unittest.TestCase):
    def assert_matches(self, cpu, gpu):
        cpu_com, cpu_state = cpu
        gpu_com, gpu_state = gpu
        self.assertEqual(gpu_com.to_bytes(), cpu_com.to_bytes())
        self.assertEqual(gpu_state.layers, cpu_state.layers)
        self.assertIs(gpu_state.commitment, gpu_com)
        self.assertIsInstance(gpu_state.enc_t, cp.ndarray)
        self.assertEqual(gpu_state.enc_t.dtype, cp.uint64)
        self.assertEqual(gpu_state.enc_t.shape, cpu_state.enc_t.shape)
        for start in range(0, gpu_com.n_cols, 256):
            stop = start + 256
            np.testing.assert_array_equal(cp.asnumpy(gpu_state.enc_t[start:stop]),
                                          cpu_state.enc_t[start:stop])

    def test_commit_sizes(self):
        rng = np.random.default_rng(20261215)
        stream = cp.cuda.get_current_stream()
        print("\nEntries | NumPy ms | GPU ms | Speed-up", flush=True)
        for bits in (14, 18, 22):
            with self.subTest(entries=1 << bits):
                side = 1 << (bits // 2)
                M = random_array(rng, (side, side))
                device = cp.asarray(M)

                start = perf_counter()
                cpu = ligero.commit(M.ravel())
                cpu_ms = 1000 * (perf_counter() - start)

                warmup = pcs_gpu.commit_gpu(device)
                self.assert_matches(cpu, warmup)
                del warmup
                samples = []
                for _ in range(3):
                    stream.synchronize()
                    start = perf_counter()
                    gpu = pcs_gpu.commit_gpu(device)
                    stream.synchronize()
                    samples.append(1000 * (perf_counter() - start))
                    del gpu
                gpu_ms = median(samples)
                print(f"2^{bits} | {cpu_ms:.3f} | {gpu_ms:.3f} | {cpu_ms / gpu_ms:.2f}x",
                      flush=True)
                del device, cpu
                cp.get_default_memory_pool().free_all_blocks()

    def test_layout_and_parameters(self):
        rng = np.random.default_rng(73)
        for shape, blowup in (((1, 1), 1), ((1, 1), 4), ((1, 16), 4),
                              ((16, 1), 2), ((4, 32), 8)):
            with self.subTest(shape=shape, blowup=blowup):
                matrix = np.asfortranarray(random_array(rng, shape))
                params = ligero.PCSParams(blowup=blowup, queries=6)
                cpu = pcs_gpu.commit_reference(matrix, params)
                gpu = pcs_gpu.commit_gpu(cp.array(matrix, order="F"), params)
                self.assert_matches(cpu, gpu)
                host_state = gpu[1].to_host()
                np.testing.assert_array_equal(host_state.M, cpu[1].M)
                np.testing.assert_array_equal(host_state.enc_t, cpu[1].enc_t)
                self.assertEqual(host_state.layers, cpu[1].layers)

        flat = random_array(rng, 256)
        params = ligero.PCSParams(m1=2)
        self.assert_matches(ligero.commit(flat, params), pcs_gpu.commit_gpu(flat, params))
        with self.assertRaises(ValueError):
            pcs_gpu.commit_gpu(cp.array([2**64 - 1], dtype=cp.uint64))
        with self.assertRaises(ValueError):
            pcs_gpu.commit_gpu(cp.zeros((2, 3), dtype=cp.uint64))

    def test_open_prover_state(self):
        from zkprobe.transcript import Transcript

        rng = np.random.default_rng(1717)
        matrix = random_array(rng, (8, 8))
        com, state = pcs_gpu.commit_gpu(cp.asarray(matrix), ligero.PCSParams(queries=12))
        r = random_array(rng, (com.m, 2), edges=False)
        value, proof = ligero.open(state.to_host(), r, Transcript())
        self.assertTrue(ligero.verify(com, r, value, proof, Transcript(), min_queries=12))
        np.testing.assert_array_equal(value, ligero.evaluate(matrix.ravel(), r))


if __name__ == "__main__":
    if cp is None:
        print(f"SKIP: {reason}. Ligero GPU tests require CuPy and a CUDA device.")
    else:
        print("CPU one run; GPU median of three warm runs with input on device. "
              "GPU time includes transfer of Merkle layers to the host.", flush=True)
        unittest.main(verbosity=2)
