#include "../../zkprobe/cuda/lwe_boot.cuh"
using namespace goldilocks;

extern "C" void body(F* m, signed char* z, long long* e, F* g, F bit, F w, F L) {
    lwe_body(m, z, e, g, bit, w, L);
}
extern "C" void pack(F* m, double* out, F w, F d, F L, F limbs, F bits) {
    lwe_pack(m, out, w, d, L, limbs, bits);
}
extern "C" void digits(F* acc, long long* shifts, double* out, F count,
                       F T, F w, F d, F L, F bits) {
    lwe_digits(acc, shifts, out, count, T, w, d, L, bits);
}
extern "C" void update(F* acc, double* sums, F size, F w, F d, F limbs, F bits) {
    lwe_update(acc, sums, size, w, d, limbs, bits);
}
