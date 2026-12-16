#include "../../zkprobe/cuda/sc.cuh"
#include <vector>
using namespace probe;

extern "C" {
void terms(const Program* p, F d, F m, E* out) {
    unsigned count = 0;
    E partial[15];
    if (d == 2) sc_terms2(*p,m,out,partial,&count,3);
    if (d == 3) sc_terms3(*p,m,out,partial,&count,3);
    if (d == 4) sc_terms4(*p,m,out,partial,&count,3);
}
void tables(const Tables* t, F n, F tiles, const E* r) {
    sc_fold(*t,n,tiles,*r);
}
void logup(const E* q, const E* h, const F* d, F ext, const E* r, F m, E* out) {
    unsigned count = 0;
    E partial[12];
    sc_logup(q,h,d,ext,r[0],r[1],m,out,partial,&count,3);
}
void inverse(const F* d, E* out, F n, const E* alpha) { sc_inverse(d,out,n,*alpha); }
void counts(const F* d, F* out, F n, F B) { sc_counts(d,out,n,B); }
void tensor(const E* a, const E* b, E* out, F n, F size) { sc_tensor(a,b,out,n,size); }
void witness(const F* exp, const F* key, const F* tw, F* D, F* ACC, F* mono,
             F batch, F N, F n, F np, F L, F lp, F bits, F tv) {
    std::vector<F> acc(2*batch*N), hat(acc.size()), digits(2*batch*N*L);
    sc_init(exp,mono,acc.data(),N,np,batch,tv);
    sc_forward(acc.data(),hat.data(),tw,N,2*batch);
    for (F i = 0; i < n; ++i) {
        sc_digits(acc.data(),exp,hat.data(),D,ACC,batch,N,np,L,lp,bits,i);
        sc_digit_ntt(D,digits.data(),tw,batch,N,np,L,lp,i);
        sc_update(digits.data(),key+i*4*L*N,hat.data(),acc.data(),tw,batch,N,L);
    }
    for (F b = 0; b < batch; ++b)
        for (F i = n; i <= np; ++i)
            for (F j = 0; j < 2*N; ++j) ACC[(b*2*np+i)*2*N+j] = hat[b*2*N+j];
}
}
