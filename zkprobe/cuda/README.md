# Goldilocks CUDA kernels

Import `from zkprobe.cuda import kernels` for CuPy or `reference` for NumPy.
Both modules use the same shapes and return new arrays. The first GPU call
loads `goldilocks.cuh` with CuPy RawModule. Calls use the current device and
stream. The first NTT for each device, length and direction uploads and
synchronizes its cached twiddle table.

Inputs are canonical `uint64` residues in `[0, 2^64 - 2^32 + 1)`. The wrappers
check shapes and dtypes and copy strided inputs to C order. They trust the
residue range. A base array **F** has one word per element. An extension
array **E** appends a final dimension of length two for `a + bX`, with
`X² = 7`. An E scalar has shape `(2,)`. Variable zero is the least significant
index bit. Matrices use row-major order.

| Function | Inputs and result |
| --- | --- |
| `add_base`, `sub_base`, `mul_base` | Two equal-shaped F arrays, elementwise F result. |
| `mul_ext`, `mul_ext_base` | E times E or E times F, same logical shape, E result. |
| `fold_base`, `fold_ext` | F or E table of length 2m and E scalar r. Returns m E values by mapping adjacent pairs (a,b) to a + r(b − a). |
| `sumcheck_round_base_ext`, `sumcheck_round_ext_ext` | Two tables of length 2m, F/E or E/E. Returns shape `(3,2)` for the dot products of the two folds at 0, 1 and 2. Block partials and final sums are modular. |
| `matvec_t(A,x)` | F matrix (d,n) and F vector (d,) produce Aᵀx of shape (n,). Tall matrices use multiple partial vectors. |
| `row_combine(A,g)` | F matrix (d,n) and E vector of length n produce Ag of shape (d,2). |
| `eq_table(r)` | k E values produce shape (2ᵏ,2). Entry i multiplies r[j] for each set bit j and 1 − r[j] otherwise. An empty point gives one. |
| `ntt`, `intt` | F batches (batch,N) with N = 1024, 2048, 4096 or 8192. Forward evaluates each row at ψ^(2j+1) in natural order, ψ = 7^((p−1)/(2N)). Inverse recovers the coefficients modulo Xᴺ + 1. |

## Tests from the repository root

```sh
g++ -std=c++14 -O2 tests/cuda/host_test.cpp -o tests/cuda/host_test
python3 tests/cuda/gen_vectors.py | tests/cuda/host_test
python3 tests/cuda/test_reference.py
python3 tests/cuda/test_kernels_gpu.py
```

The first three commands need only g++, Python and NumPy. The host build
runs the same per-element bodies and block phases serially against Python
integer vectors. The last command needs CuPy and a CUDA device with NVRTC.
It skips cleanly if unavailable. It compares all operations with NumPy,
then reports CUDA event times for both matrix operations at (4096,1024)
and (16384,1024) and both sumcheck rounds at 2²⁰ through 2²⁴ entries.
Use `--check-only` to omit timings. Timings average five warm runs and
exclude input transfers.

## Ligero commitments

`pcs_gpu.commit_gpu(M)` accepts a canonical uint64 matrix or flat table on
the GPU or in NumPy. It returns a Ligero `Commitment` and a prover state.
`state.M` and `state.enc_t` are CuPy arrays. Row j of `enc_t` is encoded
column j, using a transpose view of the row-major codewords. The Merkle
layers have the same leaf-to-root order and byte representation as the CPU
state. Call `state.to_host()` to pass it to `ligero.open`.

The encoder zero-pads each coefficient row and evaluates it at consecutive
powers of the subgroup root. SHA-256 hashes each column with prefix
`0x00` and little-endian field words. Parent hashes use `0x01` followed by
the left and right digests.

```sh
g++ -std=c++14 -O2 tests/cuda/pcs_host_test.cpp -o tests/cuda/pcs_host_test
PYTHONPATH="$PWD" python3 -B tests/cuda/gen_pcs_vectors.py | tests/cuda/pcs_host_test
PYTHONPATH="$PWD" python3 -B tests/cuda/test_pcs_gpu.py
```

## BaseFold and batched blind rotation

Install before proving and uninstall when finished. Both registrations are
process-wide and leave NumPy inputs on the reference path. Pass `xp=cp`
explicitly to the prover or to `basefold.commit`. Inputs must be canonical
and on the current device. Each module saves prior hooks for restoration.

```python
import cupy as cp
from zkprobe.cuda import fri_kernels, sc_kernels
from zkprobe.pcs import basefold
from zkprobe.transcript import Transcript

fri_kernels.install()
sc_kernels.install()
try:
    com, state = basefold.commit(table, xp=cp)
    proof = basefold.open_linear(state, W, claim, Transcript(b"example"))
    # pbsproof_c.prove_blind_rotation_batch(..., xp=cp) uses both modules.
finally:
    sc_kernels.uninstall()
    fri_kernels.uninstall()
```

### BaseFold layout and memory

The cyclic transform reads the original table in bit-reversed order and
replicates coefficients to skip the first zero-padded stages. Remaining
radix-8 passes and a possible radix-2 or radix-4 pass update one output
buffer in place. For N = 2^b, R = 2^floor(b/2), each twiddle is the product
of two lookups indexed by the low and high digits of its exponent.
Live transform memory for contiguous input is 8(n + N + R + N/R) bytes.
At n = 2^26 and N = 2^29 this is 4.5 GiB plus 384 KiB.

The prover keeps the whole SHA-256 tree on device. A leaf is one column of
the hook input. The fast path handles whole groups of eight little-endian
words and all binary parents. Other leaf lengths use the Ligero column
kernel. The prefix bytes are 0 for leaves and 1 for parents. The tree
stores M leaves first, followed by successively halved levels through the
root, using 32(2M − 1) bytes. At arity eight and N = 2^29 this is 4 GiB
minus 32 bytes, in addition to the input and codeword. Opening gathers
only queried leaves and multiproof nodes. Each codeword fold handles
the whole coset of 2 to 32 entries in one launch.

A sumcheck round reduces partial messages in the last block to finish.
An invocation-local counter keeps concurrent streams independent. The
transcript needs that message before it can supply the fold challenge.
The five hooks include a single-table fold, so `install()` also wraps
`basefold.open_linear` with an invocation-local context. It pairs the
two consecutive folds and launches them together. Calls through an
earlier imported alias of `open_linear` still work with separate folds.
Both installers disable their respective small-table CPU cutoffs.

### Blind-rotation hooks

The degree-2 through degree-4 kernels accept mixed base and extension
tables. One launch evaluates all points of up to 64 products of up to
three factors and returns a single host message. `fold_tables` handles
up to 120 tables of different even lengths per launch. Coefficients,
challenges and pointers travel as kernel arguments. The LogUp kernel
includes the unweighted term. Inversion batches eight norms per lane
and maps a zero denominator to zero.

The current main prover submits two separate groups, TA and TB. It
therefore uses two round launches and two fold launches per (t, i)
variable. A caller can combine these with the following API to get
one message and one fold launch. Pass `None` for an unweighted group
in place of its equality table.

```python
msg = sc_kernels.round_groups([(TA, TA[0], termsA), (TB, TB[0], termsB)], 3)
# Absorb msg and obtain r from the transcript.
folded = sc_kernels.fold_tables(TA + TB, r)
TA, TB = folded[:len(TA)], folded[len(TA):]
```

For rings through N = 4096, the witness builder keeps both coefficient
and NTT accumulators. Each key step captures signed digits, transforms
the digit rows, then accumulates the external product and inverts the
updated accumulator. The shared-memory NTT uses the bootstrap key's
bit-reversed order. Larger witness rings use the reference. Matrix
combinations and equality tables reuse the existing CUDA kernels.

### Checks

```sh
python3 -B tests/cuda/fri_host.py
python3 -B tests/cuda/sc_host.py
python3 -B tests/cuda/test_fri_kernels_gpu.py --large
python3 -B tests/cuda/test_sc_kernels_gpu.py
```

The host scripts compile the headers with g++ in a temporary test
directory. The GPU scripts skip when CUDA is unavailable. Omit
`--large` for the smaller suite. See [A100 timings](../../bench/fri_kernels_gpu.md)
for the benchmark commands, measured pool sizes and phase definitions.
