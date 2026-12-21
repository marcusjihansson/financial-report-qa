#include "dense.hpp"
#include "topk.hpp"
#include <cstring>

#if !defined(RETRIEVAL_PORTABLE_ONLY) && (defined(__x86_64__) || defined(__i386__)) && \
    (defined(__GNUC__) || defined(__clang__))
#define RETRIEVAL_X86 1
#include <immintrin.h>
#endif

namespace retrieval {
bool available(int backend) noexcept {
    switch (backend) {
    case scalar: return true;
#ifdef RETRIEVAL_X86
    case popcnt: return __builtin_cpu_supports("popcnt");
    case avx2: return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    case avx512: return __builtin_cpu_supports("avx512f");
    case vnni: return available(avx512) && __builtin_cpu_supports("avx512vnni");
#endif
    default: return false;
    }
}

namespace {
float hamming(const std::uint8_t* a, const std::uint8_t* b, std::size_t n, std::size_t) {
    int distance = 0;
    for (std::size_t i = 0; i < n; ++i) {
        unsigned bits = a[i] ^ b[i];
        for (; bits; bits &= bits - 1) ++distance;
    }
    return -distance;
}

#ifdef RETRIEVAL_X86
__attribute__((target("popcnt")))
float hamming64(const std::uint8_t* a, const std::uint8_t* b, std::size_t n, std::size_t) {
    int distance = 0;
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        std::uint64_t x, y;
        std::memcpy(&x, a+i, sizeof x);
        std::memcpy(&y, b+i, sizeof y);
        distance += __builtin_popcountll(x ^ y);
    }
    for (; i < n; ++i) distance += __builtin_popcount(a[i] ^ b[i]);
    return -distance;
}
#endif

float sequential(const float* a, const float* b, std::size_t n, std::size_t) {
    float sum = 0;
    for (std::size_t j = 0; j < n; ++j) sum += a[j] * b[j];
    return sum;
}

#ifdef RETRIEVAL_X86
// Only these functions require ISA extensions. Keep the dispatcher on the baseline ISA.
__attribute__((target("avx2,fma")))
float dot256(const float* a, const float* b, std::size_t n, std::size_t) {
    auto x = _mm256_setzero_ps(), y = x;
    std::size_t j = 0;
    for (; j + 16 <= n; j += 16) {
        x = _mm256_fmadd_ps(_mm256_loadu_ps(a+j), _mm256_loadu_ps(b+j), x);
        y = _mm256_fmadd_ps(_mm256_loadu_ps(a+j+8), _mm256_loadu_ps(b+j+8), y);
    }
    x = _mm256_add_ps(x, y);
    auto z = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
    z = _mm_hadd_ps(z, z);
    float sum = _mm_cvtss_f32(_mm_hadd_ps(z, z));
    for (; j < n; ++j) sum += a[j] * b[j];
    return sum;
}

__attribute__((target("avx512f")))
float dot512(const float* a, const float* b, std::size_t n, std::size_t) {
    auto x = _mm512_setzero_ps(), y = x;
    std::size_t j = 0;
    for (; j + 32 <= n; j += 32) {
        x = _mm512_fmadd_ps(_mm512_loadu_ps(a+j), _mm512_loadu_ps(b+j), x);
        y = _mm512_fmadd_ps(_mm512_loadu_ps(a+j+16), _mm512_loadu_ps(b+j+16), y);
    }
    float sum = _mm512_reduce_add_ps(_mm512_add_ps(x, y));
    for (; j < n; ++j) sum += a[j] * b[j];
    return sum;
}

__attribute__((target("avx512f,avx512vnni")))
int dot_bytes(const std::uint8_t* a, const std::int8_t* b, std::size_t n) {
    auto acc = _mm512_setzero_si512();
    std::size_t j = 0;
    for (; j + 64 <= n; j += 64)
        acc = _mm512_dpbusd_epi32(acc, _mm512_loadu_si512(a+j), _mm512_loadu_si512(b+j));
    int sum = _mm512_reduce_add_epi32(acc);
    for (; j < n; ++j) sum += a[j] * b[j];
    return sum;
}
#endif
}  // namespace

void binary_topk(const std::uint8_t* docs, const std::uint8_t* query,
                 std::size_t count, std::size_t bytes, std::size_t k,
                 std::ptrdiff_t* output, int backend) {
    if (bytes > 8192 || !available(backend) || (backend != scalar && backend != popcnt))
        throw std::invalid_argument("Invalid binary search");
    auto dot = hamming;
#ifdef RETRIEVAL_X86
    if (backend == popcnt) dot = hamming64;
#endif
    detail::scan(docs, query, count, bytes, k, output, dot);
}

void dense_topk(const float* docs, const float* query, std::size_t count,
                std::size_t width, std::size_t k, std::ptrdiff_t* output, int backend) {
    if (!available(backend)) throw std::invalid_argument("Unsupported CPU backend");
    auto dot = sequential;
    switch (backend) {
    case scalar: break;
#ifdef RETRIEVAL_X86
    case avx2: dot = dot256; break;
    case avx512: dot = dot512; break;
#endif
    default: throw std::invalid_argument("Invalid FP32 backend");
    }
    detail::scan(docs, query, count, width, k, output, dot);
}

void int8_topk(const std::uint8_t* docs, const std::int8_t* query, const float* scales,
               std::size_t count, std::size_t width, std::size_t k,
               std::ptrdiff_t* output, int backend) {
    // Even the unsigned intermediate is bounded by 65536 * 255 * 128 < INT32_MAX.
    if (!query || !scales || width > 65536 || !available(backend) ||
        (backend != scalar && backend != vnni))
        throw std::invalid_argument("Invalid INT8 search");
    // VNNI multiplies unsigned by signed bytes. Undo the +128 document offset
    // before applying each document's inverse norm. Query norm is common to all rows.
    int bias = 0;
    for (std::size_t j = 0; j < width; ++j) bias += 128 * query[j];
    auto dot = [=](const std::uint8_t* a, const std::int8_t* b, std::size_t n, std::size_t i) {
        int sum = 0;
#ifdef RETRIEVAL_X86
        if (backend == vnni) sum = dot_bytes(a, b, n);
        else
#endif
            for (std::size_t j = 0; j < n; ++j) sum += a[j] * b[j];
        return static_cast<float>(sum - bias) * scales[i];
    };
    detail::scan(docs, query, count, width, k, output, dot);
}
}  // namespace retrieval
