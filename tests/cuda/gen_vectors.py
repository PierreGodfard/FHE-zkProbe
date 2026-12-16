"""Independent Python integer oracles. Pipe stdout into host_test."""
import random

P = 2**64 - 2**32 + 1
EDGES = [0, 1, P - 1, 2**32, 2**32 - 1, 2**63, P - 2**32,
         2, P - 2, 2**32 + 1, 2**63 - 1, 2**63 + 1]


def ext(x):
    return x if isinstance(x, tuple) else (x, 0)


def eadd(x, y):
    a, b = ext(x)
    c, d = ext(y)
    return ((a + c) % P, (b + d) % P)


def esub(x, y):
    a, b = ext(x)
    c, d = ext(y)
    return ((a - c) % P, (b - d) % P)


def emul(x, y):
    a, b = ext(x)
    c, d = ext(y)
    return ((a * c + 7 * b * d) % P, (a * d + b * c) % P)


def folded(f, r):
    return [eadd(a, emul(r, esub(b, a))) for a, b in zip(f[::2], f[1::2])]


def dot(f, g):
    acc = (0, 0)
    for a, b in zip(f, g):
        acc = eadd(acc, emul(a, b))
    return acc


def sumcheck(f, g):
    return [dot(f[::2], g[::2]), dot(f[1::2], g[1::2]),
            dot(folded(f, 2), folded(g, 2))]


def equality(r):
    for i in range(1 << len(r)):
        acc = (1, 0)
        for bit, x in enumerate(r):
            acc = emul(acc, x if i >> bit & 1 else esub(1, x))
        yield acc


def transform(row, psi, inverse):
    """Recursive evaluation/interpolation at odd powers, without a twist."""
    n = len(row)
    if n == 1:
        return row
    half = n // 2
    squared = psi * psi % P
    if inverse:
        # Pair evaluations at z and -z to recover even and odd subproblems.
        inv2 = (P + 1) // 2
        even = [(x+y)*inv2 % P for x, y in zip(row, row[half:])]
        odd = [(x-y)*inv2*pow(psi, -(2*i+1), P) % P
               for i, (x, y) in enumerate(zip(row, row[half:]))]
        out = [0] * n
        out[::2] = transform(even, squared, True)
        out[1::2] = transform(odd, squared, True)
        return out
    even = transform(row[::2], squared, False)
    odd = transform(row[1::2], squared, False)
    terms = [x * pow(psi, 2*i+1, P) % P for i, x in enumerate(odd)]
    return ([(a+b) % P for a, b in zip(even, terms)] +
            [(a-b) % P for a, b in zip(even, terms)])


def cases():
    rng = random.Random(20261215)

    def base(n):
        return (EDGES + [rng.randrange(P) for _ in range(n)])[:n]

    def pairs(n):
        return list(zip(base(n), base(n)[::-1]))

    cross = [(x, y) for x in EDGES for y in EDGES]
    a = [x for x, _ in cross] + base(20000)
    b = [y for _, y in cross] + base(20000)
    yield 'add_base', (a, b), [(x + y) % P for x, y in zip(a, b)]
    yield 'sub_base', (a, b), [(x - y) % P for x, y in zip(a, b)]
    yield 'mul_base', (a, b), [x * y % P for x, y in zip(a, b)]
    yield 'neg', (a,), [(-x) % P for x in a]
    words = EDGES + [P, P + 1, 2**64 - 1]
    lo, hi = zip(*[(x, y) for x in words for y in words])
    lo = list(lo) + [rng.getrandbits(64) for _ in range(5000)]
    hi = list(hi) + [rng.getrandbits(64) for _ in range(5000)]
    yield 'reduce', (lo, hi), [(x + (y << 64)) % P for x, y in zip(lo, hi)]

    u = cross + pairs(3000)
    v = cross[::-1] + pairs(3000)
    for name, op in [('add_ext', eadd), ('sub_ext', esub), ('mul_ext', emul)]:
        yield name, (u, v), [op(x, y) for x, y in zip(u, v)]
    yield 'mul_ext_base', (u, b[:len(u)]), [emul(x, y) for x, y in zip(u, b)]
    for r in [(0, 0), (1, 0), (P - 1, P - 1), pairs(23)[12]]:
        yield 'fold_base', (a, [r]), folded(a, r)
        yield 'fold_ext', (u, [r]), folded(u, r)

    for m in (0, 1, 15, 255, 256, 257, 2049, 66001):
        g = pairs(2*m)
        f = base(2*m)
        yield 'sumcheck_round_base_ext', (f, g), sumcheck(f, g)
        f = pairs(2*m)
        yield 'sumcheck_round_ext_ext', (f, g), sumcheck(f, g)
    for d, n in [(1, 1), (13, 23), (37, 1024), (260, 513), (16385, 7)]:
        matrix, x, g = base(d*n), base(d), pairs(n)
        yield 'matvec_t', (matrix, x), [
            sum(a*b for a, b in zip(x, matrix[k::n])) % P for k in range(n)]
        yield 'row_combine', (matrix, g), [
            dot(matrix[i*n:(i+1)*n], g) for i in range(d)]
    for r in [[], [(1, 0)], [(0, 0), (1, 0), (0, 0)], cross[5:10], pairs(11)]:
        yield 'eq_table', (r,), list(equality(r))

    for n in (1024, 2048, 4096, 8192):
        psi = pow(7, (P-1) // (2*n), P)
        data = base(2*n)
        for name in ('ntt', 'intt'):
            inverse = name == 'intt'
            powers = [pow(psi, -j if inverse else j, P) for j in range(n)]
            expected = [x for i in range(0, len(data), n)
                        for x in transform(data[i:i+n], psi, inverse)]
            yield name, (data, powers, [pow(n, -1, P)]), expected


def write_vector(values):
    # Each vector starts with the number of field elements, followed by
    # one or two decimal words per element, according to the operation.
    print(len(values))
    print(' '.join(f'{v[0]} {v[1]}' if isinstance(v, tuple) else str(v)
                   for v in values))


if __name__ == '__main__':
    for name, inputs, expected in cases():
        print(name)
        for values in inputs:
            write_vector(values)
        write_vector(expected)
    print('end')
