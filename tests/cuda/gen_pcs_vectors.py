"""Generate hashlib and Ligero vectors for pcs_host_test.cpp."""
import hashlib
import random

import numpy as np

from zkprobe.pcs import _gl, ligero
from zkprobe.cuda import kernels


def main():
    rng = random.Random(1517)
    for length in (0, 1, 54, 55, 56, 57, 63, 64, 65, 119, 120, 127, 128, 129, 16385):
        data = rng.randbytes(length)
        print("sha", length, *data, hashlib.sha256(data).hexdigest())

    # The prefix puts an eight-byte entry across each internal block boundary.
    for rows, cols in ((0, 3), (1, 11), (6, 8), (7, 9), (8, 13), (9, 1),
                       (15, 2), (16, 31), (17, 4), (257, 153)):
        data = np.array([rng.getrandbits(64) for _ in range(rows * cols)],
                        dtype=np.uint64).reshape(rows, cols)
        print("leaves", rows, cols, *data.ravel(),
              *(ligero._leaf_hash(col).hex() for col in data.T))

    for pairs in (1, 2, 7, 128):
        children = [rng.randbytes(32) for _ in range(2 * pairs)]
        print("parents", pairs, *b"".join(children),
              *(ligero._node_hash(children[i], children[i + 1]).hex()
                for i in range(0, len(children), 2)))

    for rows, cols, blowup in ((1, 1, 1), (3, 1, 4), (5, 8, 2), (7, 16, 4), (9, 128, 4)):
        matrix = np.array([rng.randrange(_gl.P) for _ in range(rows * cols)],
                          dtype=np.uint64).reshape(rows, cols)
        matrix.flat[:min(4, matrix.size)] = [0, _gl.P - 1, 2**32, 2**63][:matrix.size]
        n = cols * blowup
        powers = kernels._host_powers(n, False, False)
        print("encode", rows, cols, n, *matrix.ravel(), *powers,
              *_gl.rs_encode(matrix, blowup).ravel())
    print("end")


if __name__ == "__main__":
    main()
