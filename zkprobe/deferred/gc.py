"""Garbled comparison circuits for the deferred-comparison protocol.

Garbling scheme: free-XOR (one global offset per batch, least significant bit
1), point-and-permute (the select bit of a label is its least significant
bit), half-gates for AND (Zahur, Rosulek, Evans 2015: two 128-bit rows per
AND, one row when the garbler knows one input).  Hash:

    H(tweak, label) = first 128 bits of SHA-256(session (16 B) | tweak (8 B) | label (16 B))

with a per-batch random session string and a tweak that is unique per gate and
per use (kind, comparison or gate index, sub-index).  Free-XOR with one offset
needs H to be circular correlation robust; SHA-256 is modelled as a random
oracle.  The output labels are committed with a different, full-length and
domain-separated hash (output_commit).

Labels are uint64 arrays with a trailing axis of 2 (128 bits, little endian).
Everything is vectorised over the comparisons of a batch; the only Python
loops are over the 31 bits of the borrow chain, the levels of the AND tree and
the SHA-256 calls themselves (hashlib, one call per hash: this is the cost
that dominates, see bench/deferred.md).

THE CIRCUIT (one per score).  Inputs: a = Alice's 32-bit number (known to the
garbler, so its bits are folded into the garbling as constants and cost
nothing) and b = Bob's 32-bit mask r (evaluator's input, labels delivered by
the translation table).  Output wire: msb = bit 31 of (a - b) mod 2^32.
    bo_1     = (not a_0) and b_0                                   [1 row]
    bo_{i+1} = bo_i xor ((not a_i xor bo_i) and (b_i xor bo_i))    [2 rows], i = 1..30
    msb      = a_31 xor b_31 xor bo_31
31 AND gates, 61 rows of 16 bytes.  A DECISION over T scores is the AND of the
T msb wires (T - 1 more AND gates, a balanced tree): it is 1 iff no score
reached its threshold.
"""
import hashlib

import numpy as np

U64 = np.uint64
NBITS = 32

KIND_TRANSLATE = 1
KIND_CHAIN = 2
KIND_TREE = 3
KIND_OUTPUT = 4

HASH_CALLS = [0]          # number of SHA-256 calls made by this module (statistics)


def tweak(kind, idx, sub=0):
    """uint64 tweak: kind (4 bits) | idx (40 bits) | sub (20 bits)."""
    idx = np.asarray(idx, dtype=U64)
    return (U64(kind) << U64(60)) | (idx << U64(20)) | np.asarray(sub, dtype=U64)


def hash_labels(session, tweaks, labels):
    """H(tweak, label) for arrays: tweaks uint64 (...,), labels uint64 (..., 2)."""
    labels = np.asarray(labels, dtype=U64)
    shape = labels.shape[:-1]
    lab = labels.reshape(-1, 2)
    N = lab.shape[0]
    buf = np.empty((N, 5), dtype="<u8")
    buf[:, 0:2] = np.frombuffer(session, dtype="<u8")
    buf[:, 2] = np.broadcast_to(np.asarray(tweaks, dtype=U64), shape).reshape(-1)
    buf[:, 3:5] = lab
    mv = memoryview(buf.tobytes())
    sha = hashlib.sha256
    out = b"".join([sha(mv[i:i + 40]).digest() for i in range(0, 40 * N, 40)])
    HASH_CALLS[0] += N
    return np.frombuffer(out, dtype="<u8").reshape(N, 4)[:, :2].astype(U64).reshape(shape + (2,))


def random_labels(rand_bytes, shape):
    """Uniform labels; ``rand_bytes(k)`` returns k random bytes."""
    count = int(np.prod(shape)) if shape else 1
    return np.frombuffer(rand_bytes(16 * count), dtype="<u8").astype(U64).reshape(tuple(shape) + (2,))


def random_offset(rand_bytes):
    """Free-XOR offset: uniform 128 bits with least significant bit 1."""
    d = np.frombuffer(rand_bytes(16), dtype="<u8").astype(U64).copy()
    d[0] |= U64(1)
    return d


def _sel(lbl):
    """Select bit (uint64 0/1) of labels (..., 2)."""
    return lbl[..., 0] & U64(1)


def _mask(bit, lbl):
    """bit * lbl for bit in {0, 1} (uint64 (...,)) and labels (..., 2)."""
    return lbl * bit[..., None]


# ------------------------------------------------------------------ AND gates
def garble_and(session, delta, A0, B0, tw_g, tw_e):
    """Half-gates AND.  A0, B0: zero labels (N, 2).  Returns (TG, TE, out0)."""
    pa, pb = _sel(A0), _sel(B0)
    hA0 = hash_labels(session, tw_g, A0)
    hA1 = hash_labels(session, tw_g, A0 ^ delta)
    hB0 = hash_labels(session, tw_e, B0)
    hB1 = hash_labels(session, tw_e, B0 ^ delta)
    TG = hA0 ^ hA1 ^ _mask(pb, np.broadcast_to(delta, A0.shape))
    WG0 = hA0 ^ _mask(pa, TG)
    TE = hB0 ^ hB1 ^ A0
    WE0 = hB0 ^ _mask(pb, TE ^ A0)
    return TG, TE, WG0 ^ WE0


def eval_and(session, A, B, TG, TE, tw_g, tw_e):
    """Evaluate a half-gates AND on active labels A, B (N, 2)."""
    WG = hash_labels(session, tw_g, A) ^ _mask(_sel(A), TG)
    WE = hash_labels(session, tw_e, B) ^ _mask(_sel(B), TE ^ A)
    return WG ^ WE


def garble_and_const(session, delta, g, B0, tw):
    """AND of a garbler-known bit g (uint64 0/1, (N,)) with wire B: one row."""
    pb = _sel(B0)
    h0 = hash_labels(session, tw, B0)
    h1 = hash_labels(session, tw, B0 ^ delta)
    T = h0 ^ h1 ^ _mask(g, np.broadcast_to(delta, B0.shape))
    return T, h0 ^ _mask(pb, T)


def eval_and_const(session, B, T, tw):
    return hash_labels(session, tw, B) ^ _mask(_sel(B), T)


# ------------------------------------------------- the comparison (msb of a - b)
def garble_compare(session, delta, X0, a, idx):
    """Garble msb((a - b) mod 2^32) for N comparisons.

    X0 : zero labels of Bob's input wires, uint64 (N, 32, 2)
    a  : Alice's numbers, uint64 (N,), 32 bits
    idx: uint64 (N,) comparison indices (tweak; unique within the session)
    Returns (T0 (N, 2), TG (N, 30, 2), TE (N, 30, 2), msb0 (N, 2))."""
    N = X0.shape[0]
    a = np.asarray(a, dtype=U64)
    abit = [(a >> U64(i)) & U64(1) for i in range(NBITS)]
    dl = np.broadcast_to(delta, (N, 2))
    T0, BO0 = garble_and_const(session, delta, abit[0] ^ U64(1), X0[:, 0], tweak(KIND_CHAIN, idx, 0))
    TG = np.empty((N, NBITS - 2, 2), dtype=U64)
    TE = np.empty((N, NBITS - 2, 2), dtype=U64)
    for i in range(1, NBITS - 1):
        P0 = BO0 ^ _mask(abit[i] ^ U64(1), dl)          # (not a_i) xor bo_i
        Q0 = X0[:, i] ^ BO0                             # b_i xor bo_i
        TG[:, i - 1], TE[:, i - 1], Z0 = garble_and(session, delta, P0, Q0,
                                                     tweak(KIND_CHAIN, idx, 2 * i),
                                                     tweak(KIND_CHAIN, idx, 2 * i + 1))
        BO0 = Z0 ^ BO0
    msb0 = X0[:, NBITS - 1] ^ BO0 ^ _mask(abit[NBITS - 1], dl)
    return T0, TG, TE, msb0


def eval_compare(session, X, T0, TG, TE, idx):
    """Evaluate the comparison on Bob's active labels X (N, 32, 2): label of msb."""
    BO = eval_and_const(session, X[:, 0], T0, tweak(KIND_CHAIN, idx, 0))
    for i in range(1, NBITS - 1):
        Z = eval_and(session, BO, X[:, i] ^ BO, TG[:, i - 1], TE[:, i - 1],
                     tweak(KIND_CHAIN, idx, 2 * i), tweak(KIND_CHAIN, idx, 2 * i + 1))
        BO = Z ^ BO
    return X[:, NBITS - 1] ^ BO


def plain_compare(a, b):
    """msb((a - b) mod 2^32) in the clear (reference)."""
    a = np.asarray(a, dtype=U64)
    b = np.asarray(b, dtype=U64)
    return (((a - b) & U64(0xFFFFFFFF)) >> U64(31)).astype(np.int64)


# ------------------------------------------------------------ AND tree (groups)
def tree_schedule(sizes):
    """Public gate schedule of the balanced AND trees of all groups.

    sizes: number of leaves of each group (each >= 1); the leaves of group g are
    the consecutive positions off[g] .. off[g + 1] - 1.  Returns (levels,
    n_gates).  A level is (left, right, gates, keep, is_pair): the gate
    gates[j] ANDs the nodes left[j] and right[j] = left[j] + 1 of the current
    node list; the nodes ``keep`` (last of an odd group) go up unchanged;
    ``is_pair`` says, for each node of the next level in order, whether it is
    a gate output or a kept node.  After the last level there is one node per
    group, in group order.  Both parties compute this from the sizes alone."""
    sizes = np.asarray(sizes, dtype=np.int64)
    if sizes.ndim != 1 or (sizes < 1).any():
        raise ValueError("every group needs at least one comparison")
    group = np.repeat(np.arange(sizes.size), sizes)
    levels = []
    gate = 0
    while group.size > sizes.size:
        start = np.r_[True, group[1:] != group[:-1]]
        first = np.maximum.accumulate(np.where(start, np.arange(group.size), 0))
        q = np.arange(group.size) - first                 # position inside the group
        has_next = np.r_[group[1:] == group[:-1], False]
        left = np.nonzero((q % 2 == 0) & has_next)[0]
        keep = np.nonzero((q % 2 == 0) & ~has_next)[0]
        # next level: one node per even position, in the same order
        evens = np.nonzero(q % 2 == 0)[0]
        is_pair = has_next[evens]
        gates = np.arange(gate, gate + left.size, dtype=np.int64)
        gate += left.size
        levels.append((left, left + 1, gates, keep, is_pair))
        group = group[evens]
    return levels, gate


def garble_tree(session, delta, leaf0, sizes):
    """AND of the leaves of each group.  leaf0 (N, 2) zero labels.
    Returns (TG (n_gates, 2), TE (n_gates, 2), root0 (n_groups, 2))."""
    levels, n_gates = tree_schedule(sizes)
    TG = np.empty((n_gates, 2), dtype=U64)
    TE = np.empty((n_gates, 2), dtype=U64)
    cur = leaf0
    for left, right, gates, keep, is_pair in levels:
        g = gates.astype(U64)
        tg, te, out = garble_and(session, delta, cur[left], cur[right],
                                 tweak(KIND_TREE, g, 0), tweak(KIND_TREE, g, 1))
        TG[gates], TE[gates] = tg, te
        nxt = np.empty((is_pair.size, 2), dtype=U64)
        nxt[is_pair] = out
        nxt[~is_pair] = cur[keep]
        cur = nxt
    return TG, TE, cur


def eval_tree(session, leaf, TG, TE, sizes):
    levels, n_gates = tree_schedule(sizes)
    if TG.shape != (n_gates, 2) or TE.shape != (n_gates, 2):
        raise ValueError("AND-tree tables have the wrong shape")
    cur = leaf
    for left, right, gates, keep, is_pair in levels:
        g = gates.astype(U64)
        out = eval_and(session, cur[left], cur[right], TG[gates], TE[gates],
                       tweak(KIND_TREE, g, 0), tweak(KIND_TREE, g, 1))
        nxt = np.empty((is_pair.size, 2), dtype=U64)
        nxt[is_pair] = out
        nxt[~is_pair] = cur[keep]
        cur = nxt
    return cur


# ------------------------------------------------------- translation of the inputs
def pack_keys(chunks):
    """Wire keys (..., 4) of 30-bit chunks -> 128-bit strings (..., 2) uint64."""
    c = np.asarray(chunks, dtype=U64)
    return np.stack([c[..., 0] | (c[..., 1] << U64(32)), c[..., 2] | (c[..., 3] << U64(32))], axis=-1)


def translate_garble(session, delta, K0, K1, X0, idx):
    """Translation table of Bob's input wires.

    K0, K1: Alice's two wire keys (N, 32, 4) (30-bit chunks; they differ in the
    least significant bit of chunk 0 because D_0 is odd), X0: zero labels
    (N, 32, 2).  Row [bit] of wire t is  H(K^b) xor X^b  for the b with
    lsb(K^b chunk 0) = bit.  Returns uint64 (N, 32, 2, 2)."""
    N = X0.shape[0]
    tw = tweak(KIND_TRANSLATE, np.asarray(idx, dtype=U64)[:, None], np.arange(NBITS, dtype=U64)[None, :])
    e0 = hash_labels(session, tw, pack_keys(K0)) ^ X0
    e1 = hash_labels(session, tw, pack_keys(K1)) ^ X0 ^ delta
    pos0 = (np.asarray(K0, dtype=U64)[..., 0] & U64(1)).astype(bool)      # row index of K0
    rows = np.empty((N, NBITS, 2, 2), dtype=U64)
    rows[:, :, 0] = np.where(pos0[..., None], e1, e0)
    rows[:, :, 1] = np.where(pos0[..., None], e0, e1)
    return rows


def translate_eval(session, rows, M, idx):
    """Bob: active labels (N, 32, 2) from his wire keys M (N, 32, 4)."""
    N = rows.shape[0]
    tw = tweak(KIND_TRANSLATE, np.asarray(idx, dtype=U64)[:, None], np.arange(NBITS, dtype=U64)[None, :])
    pos = (np.asarray(M, dtype=U64)[..., 0] & U64(1)).astype(np.int64)
    row = np.take_along_axis(rows, pos[:, :, None, None], axis=2)[:, :, 0]
    return row ^ hash_labels(session, tw, pack_keys(M))


# ------------------------------------------------------------------- outputs
OUTPUT_DOMAIN = b"zkprobe/deferred/gc/output-commitment/v1"
OUT_WORDS = 4             # output commitments are full 256-bit SHA-256 digests


def output_commit(session, gidx, labels):
    """Commitment to output labels: the FULL SHA-256 digest of
    (OUTPUT_DOMAIN | session (16 B) | decision index (8 B) | label (16 B)),
    as uint64 (..., 4).  Domain-separated from the gate hash H (other prefix,
    other length) and not truncated: Bob's check "the hash of my output label
    is one of the two announced values" then limits a cheating garbler to
    three outcomes per decision outside an exceptional event of probability
    at most q (q - 1) / 2^257 + 2 L / 2^256 in the random-oracle model, q
    her oracle queries and L = min(2^(32 T), 2^128) the number of distinct
    output labels Bob's input can reach for a decision over T scores (his
    input is all 32 T mask bits of the decision, not 32); the second term is
    at most 2^-127 (section 7.3 of docs/DEFERRED.md).  A 128-bit truncation
    would have had a q^2 / 2^129 birthday term."""
    labels = np.asarray(labels, dtype=U64)
    shape = labels.shape[:-1]
    lab = np.ascontiguousarray(labels.reshape(-1, 2)).astype("<u8")
    g = np.broadcast_to(np.asarray(gidx, dtype=U64), shape).reshape(-1).astype("<u8")
    out = []
    for i in range(lab.shape[0]):
        out.append(hashlib.sha256(OUTPUT_DOMAIN + session + g[i].tobytes() + lab[i].tobytes()).digest())
    HASH_CALLS[0] += lab.shape[0]
    return np.frombuffer(b"".join(out), dtype="<u8").astype(U64).reshape(shape + (OUT_WORDS,))


def output_hashes(session, delta, root0, gidx):
    """The two commitments to the output labels of each decision, SORTED as
    byte strings (so their order says nothing about which is which):
    uint64 (n, 2, 4)."""
    h0 = output_commit(session, gidx, root0)
    h1 = output_commit(session, gidx, root0 ^ delta)
    b0 = [h0[i].astype("<u8").tobytes() for i in range(h0.shape[0])]
    b1 = [h1[i].astype("<u8").tobytes() for i in range(h1.shape[0])]
    swap = np.array([x > y for x, y in zip(b0, b1)], dtype=bool).reshape(-1)
    lo = np.where(swap[:, None], h1, h0)
    hi = np.where(swap[:, None], h0, h1)
    return np.stack([lo, hi], axis=1)


def output_check(session, root, hashes, gidx):
    """Bob: is the commitment to his output label one of the two announced
    ones?  bool (n,)."""
    h = output_commit(session, gidx, root)
    return (h[:, None, :] == hashes).all(axis=2).any(axis=1)
