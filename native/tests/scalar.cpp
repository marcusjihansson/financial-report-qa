#include "dense.hpp"

#include <algorithm>
#include <cassert>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

int main() {
    std::mt19937 rng(42);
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
            retrieval::scalar_topk(docs.data(), query.data(), n, width, k, out.data());
            assert(std::equal(out.begin(), out.end(), order.begin()));
        }
    }
    retrieval::scalar_topk(nullptr, nullptr, 0, 1, 0, nullptr);
    try {
        retrieval::scalar_topk(nullptr, nullptr, 0, 1, 1, nullptr);
        return 1;
    } catch (const std::invalid_argument&) {}
}
