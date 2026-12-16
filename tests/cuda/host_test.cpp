// Build as ordinary C++ to execute all logical blocks and threads serially.
#include "../../zkprobe/cuda/goldilocks.cuh"
#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace goldilocks;
using std::vector;

std::istream& operator>>(std::istream& in, E& e) { return in >> e.a >> e.b; }
std::ostream& operator<<(std::ostream& out, E e) { return out << e.a << ',' << e.b; }
bool operator!=(E x, E y) { return x.a != y.a || x.b != y.b; }

template<class T>
vector<T> read_vector() {
    size_t n;
    if (!(std::cin >> n)) throw std::runtime_error("missing vector length");
    vector<T> values(n);
    for (T& v : values)
        if (!(std::cin >> v)) throw std::runtime_error("incomplete vector");
    return values;
}

size_t checked = 0;
template<class T>
void check(const std::string& name, const vector<T>& actual) {
    auto expected = read_vector<T>();
    if (actual.size() != expected.size()) throw std::runtime_error(name + " wrong length");
    for (size_t i = 0; i < actual.size(); ++i) {
        if (actual[i] != expected[i]) {
            std::cerr << name << '[' << i << "] got " << actual[i]
                      << ", expected " << expected[i] << '\n';
            throw std::runtime_error("mismatch");
        }
    }
    checked += actual.size();
}

template<class T, class Kernel>
void test_round(const std::string& name, Kernel kernel) {
    auto f = read_vector<T>();
    auto g = read_vector<E>();
    F m = f.size() / 2;
    // Cap the grid here to exercise both grid striding and > BLOCK partials.
    F blocks = std::min<F>(257, std::max<F>(1, (m + BLOCK - 1) / BLOCK));
    vector<Round> partial(blocks);
    vector<E> out(3);
    kernel(f.data(), g.data(), partial.data(), m, blocks);
    zk_sumcheck_finish(partial.data(), out.data(), blocks);
    check(name, out);
}

void run(const std::string& name) {
    if (name == "neg") {
        auto a = read_vector<F>();
        for (F& v : a) v = neg(v);
        check(name, a);
    } else if (name == "add_base" || name == "sub_base" || name == "mul_base" ||
               name == "reduce") {
        auto a = read_vector<F>();
        auto b = read_vector<F>();
        vector<F> out(a.size());
        if (name == "reduce") {
            for (size_t i = 0; i < a.size(); ++i) out[i] = reduce(a[i], b[i]);
        } else {
            auto kernel = name == "add_base" ? zk_add_base :
                          name == "sub_base" ? zk_sub_base : zk_mul_base;
            kernel(a.data(), b.data(), out.data(), a.size());
        }
        check(name, out);
    } else if (name == "mul_ext_base") {
        auto a = read_vector<E>();
        auto b = read_vector<F>();
        vector<E> out(a.size());
        zk_mul_ext_base(a.data(), b.data(), out.data(), out.size());
        check(name, out);
    } else if (name == "mul_ext" || name == "add_ext" || name == "sub_ext") {
        auto a = read_vector<E>();
        auto b = read_vector<E>();
        vector<E> out(a.size());
        if (name == "mul_ext") zk_mul_ext(a.data(), b.data(), out.data(), out.size());
        else for (size_t i = 0; i < out.size(); ++i)
            out[i] = name == "add_ext" ? add(a[i], b[i]) : sub(a[i], b[i]);
        check(name, out);
    } else if (name == "fold_base") {
        auto a = read_vector<F>();
        auto r = read_vector<E>();
        vector<E> out(a.size() / 2);
        zk_fold_base(a.data(), r.data(), out.data(), out.size());
        check(name, out);
    } else if (name == "fold_ext") {
        auto a = read_vector<E>();
        auto r = read_vector<E>();
        vector<E> out(a.size() / 2);
        zk_fold_ext(a.data(), r.data(), out.data(), out.size());
        check(name, out);
    } else if (name == "sumcheck_round_base_ext") {
        test_round<F>(name, zk_sumcheck_round_base_ext);
    } else if (name == "sumcheck_round_ext_ext") {
        test_round<E>(name, zk_sumcheck_round_ext_ext);
    } else if (name == "matvec_t") {
        auto matrix = read_vector<F>();
        auto x = read_vector<F>();
        vector<F> out(matrix.size() / x.size());
        F slices = std::min<F>(128, (x.size() + 127) / 128);
        vector<F> partial(slices * out.size());
        zk_matvec_t(matrix.data(), x.data(), partial.data(), x.size(), out.size(), slices);
        zk_matvec_finish(partial.data(), out.data(), out.size(), slices);
        check(name, out);
    } else if (name == "row_combine") {
        auto matrix = read_vector<F>();
        auto g = read_vector<E>();
        vector<E> out(matrix.size() / g.size());
        zk_row_combine(matrix.data(), g.data(), out.data(), out.size(), g.size());
        check(name, out);
    } else if (name == "eq_table") {
        auto r = read_vector<E>();
        vector<E> out(F(1) << r.size());
        out[0] = {1, 0};
        for (F j = 0; j < r.size(); ++j) zk_eq_expand(r.data(), out.data(), j);
        check(name, out);
    } else if (name == "ntt" || name == "intt") {
        auto data = read_vector<F>();
        auto powers = read_vector<F>();
        auto inv_n = read_vector<F>();
        F total = data.size(), n = powers.size(), bits = 0;
        while ((F(1) << bits) < n) ++bits;
        vector<F> work(total);
        zk_ntt_prepare(data.data(), powers.data(), work.data(), total, bits, name == "intt");
        for (F span = 1; span < n; span *= 2)
            zk_ntt_stage(work.data(), powers.data(), total, n / span, span);
        if (name == "intt")
            zk_ntt_finish(work.data(), powers.data(), total, n, inv_n.at(0));
        check(name, work);
    } else throw std::runtime_error("unknown case " + name);
}

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    std::string name;
    size_t cases = 0;
    while (std::cin >> name && name != "end") {
        run(name);
        ++cases;
    }
    if (!cases || name != "end") throw std::runtime_error("missing test data");
    std::cout << "PASS: " << cases << " cases, " << checked << " field elements\n";
}
