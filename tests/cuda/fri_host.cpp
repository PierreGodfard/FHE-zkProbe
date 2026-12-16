// C ABI for serial tests using the same per-thread bodies as RawModule.
#include "../../zkprobe/cuda/fri.cuh"
#include <vector>
#include <cstring>
using namespace probe;
extern "C" {
void encode(const F* in, F* out, F k, F lb, F root, F high) {
    F n = 1ULL<<(k+lb), radix = 1ULL<<((k+lb)/2);
    std::vector<F> p(radix+n/radix);
    fri_prepare(in,out,k,1ULL<<lb);
    fri_powers(p.data(),root,high,radix,p.size());
    for (F h = 1ULL<<lb; h < n; h *= 8)
        fri_ntt(out,p.data(),radix,n,h,n/h < 8 ? n/h : 8);
}
void tree(const F* in, unsigned char* out, F rows, F m) {
    if (rows%8) zkprobe_sha256::zk_pcs_hash_columns(in,out,rows,m);
    else fri_hash(in,out,rows,m,0);
    while (m > 1) {
        std::vector<F> children(4*m);
        std::memcpy(children.data(),out,32*m);
        out += 32*m;
        m /= 2;
        fri_hash(children.data(),out,8,m,1);
    }
}
void coset(const F* in, E* out, F m, F s, F ext, const Coset* args) {
    fri_cosets(in,out,m,s,ext,*args);
}
void dot(const F* f, const E* g, E* h, E* a, E* b, F m, F ext, const E* r) {
    E partial[9];
    unsigned counter = 0;
    fri_round(f,g,ext,m,h,partial,&counter,3);
    fri_tables(f,g,a,b,m,ext,*r);
}
}
