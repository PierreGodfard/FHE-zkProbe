#include "../../zkprobe/cuda/goldilocks.cuh"
#include "../../zkprobe/cuda/sha256.cuh"

#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using goldilocks::F;
using namespace zkprobe_sha256;

template<class T>
T read() {
    T value;
    if (!(std::cin >> value)) throw std::runtime_error("missing vector data");
    return value;
}

std::vector<Byte> read_bytes(U64 size) {
    std::vector<Byte> data(size);
    for (Byte& value : data) {
        auto x = read<unsigned>();
        if (x > 255) throw std::runtime_error("expected a byte");
        value = Byte(x);
    }
    return data;
}

void check_digest(const Byte* data, const std::string& expected) {
    const char* hex = "0123456789abcdef";
    std::string got;
    for (unsigned i = 0; i < 32; ++i) {
        got += hex[data[i] >> 4];
        got += hex[data[i] & 15];
    }
    if (got != expected) throw std::runtime_error("digest " + got + " != " + expected);
}

void check_sha(const std::string& msg, const std::string& expected) {
    Byte digest[32];
    sha256(reinterpret_cast<const Byte*>(msg.data()), msg.size(), digest);
    check_digest(digest, expected);
}

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    check_sha("", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    check_sha("abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    check_sha("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
              "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    check_sha(std::string(1000000, 'a'),
              "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");

    unsigned vectors = 0;
    while (true) {
        auto operation = read<std::string>();
        if (operation == "end") break;
        if (operation == "sha") {
            auto message = read_bytes(read<U64>());
            Byte digest[32];
            sha256(message.data(), message.size(), digest);
            check_digest(digest, read<std::string>());
        } else if (operation == "leaves") {
            auto rows = read<U64>(), cols = read<U64>();
            std::vector<U64> matrix(rows * cols);
            for (auto& elem : matrix) elem = read<U64>();
            std::vector<Byte> leaves(32 * cols);
            zk_pcs_hash_columns(matrix.data(), leaves.data(), rows, cols);
            for (U64 i = 0; i < cols; ++i)
                check_digest(leaves.data() + 32 * i, read<std::string>());
        } else if (operation == "parents") {
            auto pairs = read<U64>();
            auto children = read_bytes(64 * pairs);
            std::vector<Byte> parents(32 * pairs);
            zk_pcs_merkle_level(children.data(), parents.data(), pairs);
            for (U64 i = 0; i < pairs; ++i)
                check_digest(parents.data() + 32 * i, read<std::string>());
        } else if (operation == "encode") {
            auto rows = read<F>(), cols = read<F>(), n = read<F>();
            std::vector<F> matrix(rows * cols), powers(n), work(rows * n);
            for (auto& x : matrix) x = read<F>();
            for (auto& x : powers) x = read<F>();
            F bits = 0;
            while ((F(1) << bits) < n) ++bits;
            goldilocks::zk_rs_prepare(matrix.data(), work.data(), work.size(), cols, bits);
            for (F span = 1; span < n; span *= 2)
                goldilocks::zk_ntt_stage(work.data(), powers.data(), work.size(),
                                        n / (2 * span), span);
            for (auto x : work)
                if (x != read<F>()) throw std::runtime_error("wrong Reed-Solomon encoding");
        } else {
            throw std::runtime_error("unknown vector type " + operation);
        }
        ++vectors;
    }
    if (!vectors) throw std::runtime_error("missing vectors");
    std::cout << "PASS: 4 known SHA-256 vectors and " << vectors
              << " hashlib/Ligero vector cases\n";
}
