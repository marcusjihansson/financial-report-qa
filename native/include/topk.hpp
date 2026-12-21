#pragma once

#include <algorithm>
#include <cstddef>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace retrieval::detail {
struct Hit {
    float score;
    std::ptrdiff_t id;
};

// With this ordering the heap root is the worst retained hit.
inline bool better(const Hit& a, const Hit& b) noexcept {
    return a.score == b.score ? a.id < b.id : a.score > b.score;
}
template<class Document, class Query, class Score>
void scan(const Document* docs, const Query* query, std::size_t count,
          std::size_t width, std::size_t k, std::ptrdiff_t* output, Score dot) {
    if (!width || k > count || count > std::numeric_limits<std::ptrdiff_t>::max() / width)
        throw std::invalid_argument("Invalid search dimensions");
    if (!k) return;
    if (!docs || !query || !output) throw std::invalid_argument("Null search buffer");

    std::vector<Hit> heap;
    heap.reserve(k);
    for (std::size_t i = 0; i < count; ++i) {
        const auto* row = docs + i * width;
        const float score = dot(row, query, width, i);
        if (!std::isfinite(score)) throw std::invalid_argument("Non-finite dot product");
        const Hit hit{score, static_cast<std::ptrdiff_t>(i)};
        if (heap.size() == k) {
            if (!better(hit, heap.front())) continue;
            std::pop_heap(heap.begin(), heap.end(), better);
            heap.pop_back();
        }
        heap.push_back(hit);
        std::push_heap(heap.begin(), heap.end(), better);
    }
    std::sort_heap(heap.begin(), heap.end(), better);
    for (std::size_t i = 0; i < k; ++i) output[i] = heap[i].id;
}
}  // namespace retrieval::detail
