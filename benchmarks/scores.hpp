#pragma once
#include <algorithm>
#include <cstddef>

namespace retrieval {
// Five contiguous unit vectors per query: three documents, then two facts.
inline void score(const float* inputs, float* results, std::size_t count,
                  std::size_t width) noexcept {
    for (std::size_t i = 0; i < count; ++i) {
        const auto* facts = inputs + 3 * width;
        for (std::size_t doc = 0; doc < 3; ++doc) {
            const auto* vector = inputs + doc * width;
            double a = 0, b = 0;
            for (std::size_t j = 0; j < width; ++j) {
                a += vector[j] * facts[j];
                b += vector[j] * facts[width + j];
            }
            *results++ = std::clamp(a, 0.0, 1.0);
            *results++ = std::clamp(b, 0.0, 1.0);
        }
        inputs += 5 * width;
    }
}
}  // namespace retrieval
