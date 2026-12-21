#include "dense.hpp"

#include <algorithm>
#include <cassert>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

int main() {
#ifdef RETRIEVAL_PORTABLE_ONLY
    for (auto backend : {retrieval::avx2, retrieval::avx512, retrieval::vnni, retrieval::popcnt}) {
        assert(!retrieval::available(backend));
        try {
            retrieval::dense_topk(nullptr, nullptr, 0, 1, 0, nullptr, backend);
            return 1;
        } catch (const std::invalid_argument&) {}
    }
#endif
    std::mt19937 rng(42);
    for (std::size_t width : {1, 7, 8, 9, 48, 49}) {
        std::vector<std::uint8_t> bytes(3 * width, 255), query(width, 0);
        bytes.back() = 0;
        bytes[width] = 127;
        for (auto backend : {retrieval::scalar, retrieval::popcnt}) {
            if (!retrieval::available(backend)) continue;
            std::vector<std::ptrdiff_t> out(3);
            retrieval::binary_topk(bytes.data(), query.data(), 3, width, 3, out.data(), backend);
            assert((out == std::vector<std::ptrdiff_t>{2, 1, 0}));
        }
    }
    for (std::size_t width : {1, 7, 64, 384, 385}) {
        constexpr std::size_t n = 257;
        std::vector<float> docs(n * width), query(width), scores(n);
        auto sample = [&]() { return static_cast<int>(rng() % 11) - 5; };
        std::generate(docs.begin(), docs.end(), sample);
        std::generate(query.begin(), query.end(), sample);
        for (std::size_t i = 0; i < n; ++i)
            scores[i] = std::inner_product(query.begin(), query.end(), docs.data() + i * width, 0.f);
        std::vector<std::ptrdiff_t> order(n);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) { return scores[a] > scores[b]; });
        for (std::size_t k : {0, 1, 5, 200, 257}) {
            std::vector<std::ptrdiff_t> out(k);
            for (auto backend : {retrieval::scalar, retrieval::avx2, retrieval::avx512}) {
                if (!retrieval::available(backend)) continue;
                retrieval::dense_topk(docs.data(), query.data(), n, width, k, out.data(), backend);
                assert(std::equal(out.begin(), out.end(), order.begin()));
            }
            std::vector<std::uint8_t> bytes(docs.size());
            std::transform(docs.begin(), docs.end(), bytes.begin(), [](float x) { return x + 128; });
            std::vector<std::int8_t> q(query.begin(), query.end());
            std::vector<float> scales(n, 1.f);
            for (auto backend : {retrieval::scalar, retrieval::vnni}) {
                if (!retrieval::available(backend)) continue;
                retrieval::int8_topk(bytes.data(), q.data(), scales.data(), n, width, k,
                                     out.data(), backend);
                assert(std::equal(out.begin(), out.end(), order.begin()));
            }
        }
    }
    retrieval::scalar_topk(nullptr, nullptr, 0, 1, 0, nullptr);
    try {
        retrieval::scalar_topk(nullptr, nullptr, 0, 1, 1, nullptr);
        return 1;
    } catch (const std::invalid_argument&) {}
}
