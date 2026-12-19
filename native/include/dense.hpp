#pragma once

#include <cstddef>

namespace retrieval {
// Caller owns contiguous row-major float buffers and an output of k positions.
// The wrapper clamps k to the row count. No pointers survive the call.
void scalar_topk(const float* docs, const float* query, std::size_t count,
                 std::size_t width, std::size_t k, std::ptrdiff_t* output);
}  // namespace retrieval
