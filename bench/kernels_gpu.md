# Goldilocks kernel benchmarks

GPU **NVIDIA A100-SXM4-80GB**, Python 3.12.3, NumPy 2.1.2, CuPy 14.2.0.

Run `PYTHONPATH="$PWD" python3 -B tests/cuda/benchmark_kernels_gpu.py` from the repository root.

GPU times are the median of 5 CUDA event measurements after one warm-up, with the stream synchronized before reading the events. Each NumPy time is one call. Input generation, transfers, and result checks are outside both timings. All measured NumPy outputs are checked for exact equality against CUDA. NumPy is limited to 20 s per case and 140 s across the suite.

| Kernel | Size | NumPy seconds | GPU milliseconds | Speed-up |
| --- | --- | ---: | ---: | ---: |
| matvec_t | (4096, 1024) | 0.123658 | 0.104736 | 1180.66× |
| row_combine | (4096, 1024) | 0.550616 | 0.060416 | 9113.74× |
| matvec_t | (4096, 2560) | 0.257380 | 0.130272 | 1975.71× |
| row_combine | (4096, 2560) | 1.265653 | 0.132736 | 9535.12× |
| matvec_t | (16384, 2560) | 1.018425 | 0.333568 | 3053.12× |
| row_combine | (16384, 2560) | 5.164703 | 0.490272 | 10534.36× |
| sumcheck_round_base_ext | 2^20 entries | 0.192915 | 0.049280 | 3914.68× |
| sumcheck_round_ext_ext | 2^20 entries | 0.278475 | 0.069824 | 3988.25× |
| fold_base | 2^20 entries | 0.073281 | 0.021184 | 3459.27× |
| fold_ext | 2^20 entries | 0.126005 | 0.023936 | 5264.26× |
| eq_table | 20 variables | 0.309564 | 0.220800 | 1402.01× |
| sumcheck_round_base_ext | 2^22 entries | 0.754072 | 0.127200 | 5928.24× |
| sumcheck_round_ext_ext | 2^22 entries | 1.044873 | 0.202112 | 5169.77× |
| fold_base | 2^22 entries | 0.415261 | 0.045344 | 9158.02× |
| fold_ext | 2^22 entries | 0.650325 | 0.070368 | 9241.78× |
| eq_table | 22 variables | 1.758669 | 0.232576 | 7561.70× |
| sumcheck_round_base_ext | 2^24 entries | 2.895619 | 0.345856 | 8372.32× |
| sumcheck_round_ext_ext | 2^24 entries | 4.135879 | 0.667616 | 6195.00× |
| fold_base | 2^24 entries | 2.682483 | 0.166272 | 16133.10× |
| fold_ext | 2^24 entries | 6.944958 | 0.259712 | 26741.00× |
| eq_table | 24 variables | 13.599631 | 0.605568 | 22457.65× |
| ntt | N=1024, batch=16 | 0.005930 | 0.126944 | 46.72× |
| intt | N=1024, batch=16 | 0.005917 | 0.142368 | 41.56× |
| ntt | N=2048, batch=16 | 0.011901 | 0.132416 | 89.87× |
| intt | N=2048, batch=16 | 0.011924 | 0.146336 | 81.48× |
| ntt | N=1024, batch=256 | 0.050846 | 0.123200 | 412.71× |
| intt | N=1024, batch=256 | 0.052597 | 0.140480 | 374.41× |
| ntt | N=2048, batch=256 | 0.121865 | 0.138368 | 880.73× |
| intt | N=2048, batch=256 | 0.124498 | 0.142432 | 874.09× |
| ntt | N=1024, batch=4096 | 1.518040 | 0.561472 | 2703.68× |
| intt | N=1024, batch=4096 | 1.501066 | 0.614176 | 2444.03× |
| ntt | N=2048, batch=4096 | 3.913786 | 1.176384 | 3326.96× |
| intt | N=2048, batch=4096 | 4.058207 | 1.275040 | 3182.81× |
