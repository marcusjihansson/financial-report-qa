#pragma once

#include <cstddef>
#include <cstdint>

namespace retrieval {
// Caller owns contiguous row-major float buffers and an output of k positions.
// The wrapper clamps k to the row count. No pointers survive the call.
enum Backend { scalar, avx2, avx512, vnni, popcnt };
void binary_topk(const std::uint8_t* docs, const std::uint8_t* query,
                 std::size_t count, std::size_t bytes, std::size_t k,
                 std::ptrdiff_t* output, int backend);
bool available(int backend) noexcept;
void dense_topk(const float* docs, const float* query, std::size_t count,
                std::size_t width, std::size_t k, std::ptrdiff_t* output, int backend);
inline void scalar_topk(const float* docs, const float* query, std::size_t count,
                        std::size_t width, std::size_t k, std::ptrdiff_t* output) {
    dense_topk(docs, query, count, width, k, output, scalar);
}
void int8_topk(const std::uint8_t* docs, const std::int8_t* query, const float* scales,
               std::size_t count, std::size_t width, std::size_t k,
               std::ptrdiff_t* output, int backend);
}  // namespace retrieval
