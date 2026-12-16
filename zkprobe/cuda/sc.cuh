#include "round_reduce.cuh"

#if defined(__CUDACC_RTC__) && __CUDACC_VER_MAJOR__ >= 12 && __CUDA_ARCH__ >= 700
#define SC_PARAM const __grid_constant__
#else
#define SC_PARAM const
#endif

namespace probe {
PROBE_DEVICE E load(const F* p, F i, bool ext) {
    return ext ? reinterpret_cast<const E*>(p)[i] : E{p[i],0};
}

struct Line {
    E v, delta;
    PROBE_DEVICE Line(const F* p, F j, bool ext) {
        v = p ? load(p,2*j,ext) : E{1,0};
        delta = p ? sub(load(p,2*j+1,ext),v) : E{};
    }
    PROBE_DEVICE Line(const E* p, F j) : v(p[2*j]), delta(sub(p[2*j+1],v)) {}
    PROBE_DEVICE void step() { v = add(v,delta); }
};

// By-value metadata: up to 64 products and two disjoint summation
// domains. A null eq pointer denotes an unweighted sum.
struct Term {
    const F* a;
    const F* b;
    const F* c;
    F flags; // bits 0..2 extension-valued operands, bit 3 coefficient
    E coeff;
};
struct Program {
    const E* eq[2];
    F split, first, count;
    Term terms[64];
};
static_assert(sizeof(Program) == 8*(5+6*64), "round argument ABI");

template<int K>
struct Terms {
    const Program* p;
    PROBE_DEVICE void operator()(F j, E* acc) const {
        bool second = j >= p->split;
        if (second) j -= p->split;
        E sum[K]{};
        for (F i = second ? p->first : 0; i < (second ? p->count : p->first); ++i) {
            const Term& t = p->terms[i];
            Line a(t.a,j,t.flags&1), b(t.b,j,t.flags&2), c(t.c,j,t.flags&4);
            #pragma unroll 1
            for (int e = 0; e < K; ++e) {
                E v = a.v;
                if (t.b) v = mul(v,b.v);
                if (t.c) v = mul(v,c.v);
                if (t.flags&8) v = mul(v,t.coeff);
                sum[e] = add(sum[e],v);
                a.step(); b.step(); c.step();
            }
        }
        const E* eq = p->eq[second];
        Line q(reinterpret_cast<const F*>(eq),j,true);
        #pragma unroll 1
        for (int e = 0; e < K; ++e) {
            acc[e] = add(acc[e],eq ? mul(q.v,sum[e]) : sum[e]);
            q.step();
        }
    }
};

PROBE_KERNEL sc_terms2(SC_PARAM Program p, F pairs, E* out, E* partial,
                       unsigned* counter, F blocks) {
    round_sum<3>(Terms<3>{&p},pairs,out,partial,counter,blocks);
}
PROBE_KERNEL sc_terms3(SC_PARAM Program p, F pairs, E* out, E* partial,
                       unsigned* counter, F blocks) {
    round_sum<4>(Terms<4>{&p},pairs,out,partial,counter,blocks);
}
PROBE_KERNEL sc_terms4(SC_PARAM Program p, F pairs, E* out, E* partial,
                       unsigned* counter, F blocks) {
    round_sum<5>(Terms<5>{&p},pairs,out,partial,counter,blocks);
}

struct LogUp {
    const E* eq;
    const E* h;
    const F* d;
    F ext;
    E alpha, beta;
    PROBE_DEVICE void operator()(F j, E* acc) const {
        Line q(eq,j), v(h,j), z(d,j,ext);
        #pragma unroll 1
        for (int e = 0; e < 4; ++e) {
            E w = add(mul(q.v,sub(alpha,z.v)),beta);
            acc[e] = add(acc[e],mul(v.v,w));
            q.step(); v.step(); z.step();
        }
    }
};
PROBE_KERNEL sc_logup(const E* eq, const E* h, const F* d, F ext, E alpha,
                      E beta, F pairs, E* out, E* partial, unsigned* counter, F blocks) {
    round_sum<4>(LogUp{eq,h,d,ext,alpha,beta},pairs,out,partial,counter,blocks);
}

struct Table { const F* input; E* output; F pairs, ext; };
struct Tables { Table t[120]; };
static_assert(sizeof(Tables) == 8*4*120, "fold argument ABI");
PROBE_KERNEL sc_fold(SC_PARAM Tables tables, F count, F tiles, E r) {
    PROBE_BLOCKS(b, count*tiles) {
        const Table& t = tables.t[b%count];
        PROBE_LANES(lane,BLOCK) {
            for (F j = (b/count)*BLOCK+lane; j < t.pairs; j += tiles*BLOCK) {
                const F* f = t.input;
                const E* e = reinterpret_cast<const E*>(f);
                t.output[j] = t.ext ? fold(e[2*j],e[2*j+1],r) : fold(f[2*j],f[2*j+1],r);
            }
        }
    }
}

// Montgomery's trick on eight norms per lane. A zero norm contributes
// one to the product and maps to zero without affecting its neighbours.
PROBE_KERNEL sc_inverse(const F* d, E* out, F n, E alpha) {
    constexpr int M = 8;
    F stride = (n+M-1)/M;
    F bb = mul(7,mul(alpha.b,alpha.b));
    PROBE_FOR(j,stride) {
        F prefix[M], norm[M], a[M], u = 1;
        #pragma unroll
        for (int t = 0; t < M; ++t) {
            F i = j+t*stride;
            a[t] = i < n ? sub(alpha.a,d[i]) : 0;
            norm[t] = sub(mul(a[t],a[t]),bb);
            prefix[t] = u;
            if (norm[t]) u = mul(u,norm[t]);
        }
        F v = 1;
        #pragma unroll 1
        for (F e = P-2; e; e >>= 1) {
            if (e&1) v = mul(v,u);
            u = mul(u,u);
        }
        #pragma unroll
        for (int t = M-1; t >= 0; --t) {
            F i = j+t*stride;
            F inv = norm[t] ? mul(v,prefix[t]) : 0;
            if (i < n) out[i] = mul(E{a[t],neg(alpha.b)},inv);
            if (norm[t]) v = mul(v,norm[t]);
        }
    }
}

PROBE_KERNEL sc_counts(const F* d, F* counts, F n, F B) {
    PROBE_FOR(i,n) {
        F k = add(d[i], B/2);
        if (k <= B) {
#if defined(__CUDACC__) || defined(__CUDACC_RTC__)
            atomicAdd(counts+k,1ULL);
#else
            ++counts[k];
#endif
        }
    }
}

PROBE_KERNEL sc_tensor(const E* hi, const E* lo, E* out, F n, F size) {
    PROBE_FOR(i,size) out[i] = mul(hi[i/n],lo[i%n]);
}

// Shared-memory DIF forward / DIT inverse, in the bit-reversed slot
// order of threshold._gl. tw contains twist, untwist, omega^j, omega^-j.
PROBE_DEVICE void transform(F* a, const F* tw, unsigned n, bool inverse) {
    const F* w = tw + 2*n + (inverse ? n/2 : 0);
    PROBE_SYNC();
    for (unsigned h = inverse ? 1 : n/2; h && h < n; h = inverse ? 2*h : h/2) {
        PROBE_LANES(t,n/2) {
            unsigned j = t & (h-1), i = 2*t-j;
            F u = a[i], v = a[i+h], z = w[j*(n/(2*h))];
            if (inverse) v = mul(v,z);
            a[i] = add(u,v);
            a[i+h] = inverse ? sub(u,v) : mul(sub(u,v),z);
        }
        PROBE_SYNC();
    }
}

PROBE_KERNEL sc_forward(const F* x, F* out, const F* tw, F N, F rows) {
    PROBE_SHARED F a[4096];
    PROBE_BLOCKS(b,rows) {
        PROBE_LANES(t,N) a[t] = mul(x[b*N+t],tw[t]);
        transform(a,tw,N,false);
        PROBE_LANES(t,N) out[b*N+t] = a[t];
        PROBE_SYNC();
    }
}

// Initialize the coefficient accumulator, X^(-b) * TV in component 1,
// and all monomials including the dummy steps and initial rotation.
PROBE_KERNEL sc_init(const F* exps, F* mono, F* acc, F N, F np, F batch, F tv) {
    PROBE_FOR(i,batch*2*np*N) {
        F j = i%N, row = i/N, e = exps[row];
        mono[i] = (e%N == j) ? (e >= N ? P-1 : 1) : 0;
        if (row%(2*np) == np) {
            F off = row/(2*np)*2*N+j;
            acc[off] = 0;
            acc[off+N] = ((j-e)&N) ? neg(tv) : tv;
        }
    }
}

// Capture current ACC and signed digits while applying the monomial
// difference. Arithmetic right shifts implement floor division.
PROBE_KERNEL sc_digits(const F* acc, const F* exps, const F* hat, F* D, F* ACC,
                       F batch, F N, F np, F L, F lp, F bits, F step) {
    PROBE_FOR(i,batch*2*N) {
        F b = i/(2*N), j = i%N, k = (i/N)&1;
        F src = (j-exps[b*2*np+step]) & (2*N-1);
        F v = acc[i-j+(src%N)];
        F x = sub(src >= N ? neg(v) : v,acc[i]);
        long long a = x > P/2 ? -static_cast<long long>(P-x) : static_cast<long long>(x);
        F base = F(1)<<bits;
        for (F l = 0; l < L; ++l) {
            F low = F(a)&(base-1);
            bool carry = low >= base/2;
            F digit = l+1 == L ? F(a) : (carry ? low-base : low);
            D[(((b*np+step)*2+k)*lp+l)*N+j] = (digit>>63) ? digit+P : digit;
            a = (a>>bits) + int(carry);
        }
        ACC[((b*2*np+step)*2+k)*N+j] = hat[i];
    }
}

// One block per digit row. The input stride includes both padding axes.
PROBE_KERNEL sc_digit_ntt(const F* D, F* out, const F* tw, F batch, F N, F np,
                          F L, F lp, F step) {
    PROBE_SHARED F a[4096];
    PROBE_BLOCKS(b,batch*2*L) {
        F row = ((b/(2*L)*np+step)*2+(b/L)%2)*lp+b%L;
        PROBE_LANES(t,N) a[t] = mul(D[row*N+t],tw[t]);
        transform(a,tw,N,false);
        PROBE_LANES(t,N) out[b*N+t] = a[t];
        PROBE_SYNC();
    }
}

// Keep the running accumulator in both representations. Linearity
// saves a second forward NTT and avoids a broadcasted product tensor.
PROBE_KERNEL sc_update(const F* digits, const F* key, F* hat, F* acc,
                       const F* tw, F batch, F N, F L) {
    PROBE_SHARED F a[4096];
    PROBE_BLOCKS(b,batch*2) {
        PROBE_LANES(t,N) {
            F x = hat[b*N+t];
            for (F i = 0; i < 2*L; ++i)
                x = add(x,mul(digits[(b/2*2*L+i)*N+t],key[(i*2+b%2)*N+t]));
            a[t] = x;
            hat[b*N+t] = x;
        }
        transform(a,tw,N,true);
        PROBE_LANES(t,N) acc[b*N+t] = mul(a[t],tw[N+t]);
        PROBE_SYNC();
    }
}
} // namespace probe
