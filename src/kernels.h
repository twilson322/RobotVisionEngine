#pragma once

/* The inner loops. Each processor describes its vectors in an Isa, and the loops below are written once.
   All results are whole numbers, so every processor gives the same bits. */

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__AVX512VNNI__) && defined(__AVX512VBMI__)
#include <immintrin.h>
#define RVE_AVX512 1
#elif defined(__AVX2__)
#include <immintrin.h>
#define RVE_AVX2 1
#elif defined(__ARM_FEATURE_DOTPROD)
#include <arm_neon.h>
#define RVE_NEON 1
#elif defined(__wasm_simd128__)
#include <wasm_simd128.h>
#define RVE_WASM 1
#endif

namespace rve::kernels {

/* What an Isa has to offer:
     kLanes      sums in one vector
     kVectors    vectors in one panel of outputs
     kPixels     pixels that are worked on together
     kGroup      neighboring inputs that go into one sum at once
     kShift      taken from every input first, for processors that only multiply signed numbers
     Weight      how weights are stored */

struct Scalar {
    static constexpr const char* kName = "portable C++";
    static constexpr int kLanes = 4, kVectors = 2, kPixels = 2, kGroup = 4, kShift = 0;
    using Weight = std::int8_t;
    struct Sums { std::int32_t lane[4]; };
    struct Inputs { std::uint8_t value[4]; };
    struct Pairs { std::int32_t first[4], second[4]; };

    static Sums load(const std::int32_t* from) {
        Sums sums;
        std::memcpy(sums.lane, from, sizeof(sums));
        return sums;
    }
    static void store(std::int32_t* to, Sums sums) { std::memcpy(to, sums.lane, sizeof(sums)); }
    static Inputs spread(const std::uint8_t* from) {
        Inputs inputs;
        std::memcpy(inputs.value, from, 4);
        return inputs;
    }
    static Sums add_products(Sums sums, Inputs inputs, const Weight* weights) {
        for (int l = 0; l < 4; l++)
            for (int g = 0; g < 4; g++) sums.lane[l] += inputs.value[g] * weights[4 * l + g];
        return sums;
    }
    static Pairs pair(const std::uint8_t* first, const std::uint8_t* second) {
        Pairs pairs;
        for (int l = 0; l < 4; l++) pairs.first[l] = first[l], pairs.second[l] = second[l];
        return pairs;
    }
    static Sums add_pairs(Sums sums, Pairs pairs, const std::int16_t* weights) {
        for (int l = 0; l < 4; l++)
            sums.lane[l] += pairs.first[l] * weights[2 * l] + pairs.second[l] * weights[2 * l + 1];
        return sums;
    }
};

#if RVE_AVX512
struct Native {
    static constexpr const char* kName = "AVX-512 VNNI";
    static constexpr int kLanes = 16, kVectors = 3, kPixels = 8, kGroup = 4, kShift = 0;
    using Weight = std::int8_t;
    using Sums = __m512i;
    using Inputs = __m512i;
    using Pairs = __m512i;

    static Sums load(const std::int32_t* from) { return _mm512_loadu_si512(from); }
    static void store(std::int32_t* to, Sums sums) { _mm512_storeu_si512(to, sums); }
    static Inputs spread(const std::uint8_t* from) {
        std::int32_t four;
        std::memcpy(&four, from, 4);
        return _mm512_set1_epi32(four);
    }
    static Sums add_products(Sums sums, Inputs inputs, const Weight* weights) {
        return _mm512_dpbusd_epi32(sums, inputs, _mm512_loadu_si512(weights));
    }
    static Pairs pair(const std::uint8_t* first, const std::uint8_t* second) {
        const __m512i a = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(first)));
        const __m512i b = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(second)));
        return _mm512_or_si512(a, _mm512_slli_epi32(b, 16));
    }
    static Sums add_pairs(Sums sums, Pairs pairs, const std::int16_t* weights) {
        return _mm512_dpwssd_epi32(sums, pairs, _mm512_loadu_si512(weights));
    }
};
#elif RVE_AVX2
struct Native {
    static constexpr const char* kName = "AVX2";
    static constexpr int kLanes = 8, kVectors = 2, kPixels = 5, kGroup = 2, kShift = 0;
    using Weight = std::int16_t;
    using Sums = __m256i;
    using Inputs = __m256i;
    using Pairs = __m256i;

    static Sums load(const std::int32_t* from) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(from)); }
    static void store(std::int32_t* to, Sums sums) { _mm256_storeu_si256(reinterpret_cast<__m256i*>(to), sums); }
    static Inputs spread(const std::uint8_t* from) {
        std::int16_t two;
        std::memcpy(&two, from, 2);
        return _mm256_cvtepu8_epi16(_mm_set1_epi16(two));
    }
    static Sums add_products(Sums sums, Inputs inputs, const Weight* weights) {
        return _mm256_add_epi32(sums, _mm256_madd_epi16(inputs, load(reinterpret_cast<const std::int32_t*>(weights))));
    }
    static Pairs pair(const std::uint8_t* first, const std::uint8_t* second) {
        const __m256i a = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(first)));
        const __m256i b = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(second)));
        return _mm256_or_si256(a, _mm256_slli_epi32(b, 16));
    }
    static Sums add_pairs(Sums sums, Pairs pairs, const std::int16_t* weights) {
        return add_products(sums, pairs, weights);
    }
};
#elif RVE_NEON
struct Native {
    static constexpr const char* kName = "ARM NEON";
    static constexpr int kLanes = 4, kVectors = 2, kPixels = 6, kGroup = 4, kShift = 128;
    using Weight = std::int8_t;
    using Sums = int32x4_t;
    using Inputs = int8x16_t;
    struct Pairs { int16x4_t first, second; };

    static Sums load(const std::int32_t* from) { return vld1q_s32(from); }
    static void store(std::int32_t* to, Sums sums) { vst1q_s32(to, sums); }
    static Inputs spread(const std::uint8_t* from) {
        std::uint32_t four;
        std::memcpy(&four, from, 4);
        return vreinterpretq_s8_u32(vdupq_n_u32(four ^ 0x80808080u));
    }
    static Sums add_products(Sums sums, Inputs inputs, const Weight* weights) {
        return vdotq_s32(sums, inputs, vld1q_s8(weights));
    }
    static int16x4_t widen(const std::uint8_t* from) {
        std::uint32_t four;
        std::memcpy(&four, from, 4);
        const int8x8_t moved = vreinterpret_s8_u32(vdup_n_u32(four ^ 0x80808080u));
        return vget_low_s16(vmovl_s8(moved));
    }
    static Pairs pair(const std::uint8_t* first, const std::uint8_t* second) { return {widen(first), widen(second)}; }
    static Sums add_pairs(Sums sums, Pairs pairs, const std::int16_t* weights) {
        const int16x4x2_t both = vld2_s16(weights);
        return vmlal_s16(vmlal_s16(sums, pairs.first, both.val[0]), pairs.second, both.val[1]);
    }
};
#elif RVE_WASM
struct Native {
    static constexpr const char* kName = "WebAssembly SIMD";
    static constexpr int kLanes = 4, kVectors = 2, kPixels = 4, kGroup = 2, kShift = 0;
    using Weight = std::int16_t;
    using Sums = v128_t;
    using Inputs = v128_t;
    using Pairs = v128_t;

    static Sums load(const std::int32_t* from) { return wasm_v128_load(from); }
    static void store(std::int32_t* to, Sums sums) { wasm_v128_store(to, sums); }
    static Inputs spread(const std::uint8_t* from) { return wasm_u16x8_extend_low_u8x16(wasm_v128_load16_splat(from)); }
    static Sums add_products(Sums sums, Inputs inputs, const Weight* weights) {
        return wasm_i32x4_add(sums, wasm_i32x4_dot_i16x8(inputs, wasm_v128_load(weights)));
    }
    static Pairs pair(const std::uint8_t* first, const std::uint8_t* second) {
        const v128_t both = wasm_i8x16_shuffle(wasm_v128_load32_zero(first), wasm_v128_load32_zero(second), 0, 16, 1,
                                               17, 2, 18, 3, 19, 0, 0, 0, 0, 0, 0, 0, 0);
        return wasm_u16x8_extend_low_u8x16(both);
    }
    static Sums add_pairs(Sums sums, Pairs pairs, const std::int16_t* weights) {
        return add_products(sums, pairs, weights);
    }
};
#else
using Native = Scalar;
#endif

template <class Isa>
constexpr int kPanel = Isa::kLanes * Isa::kVectors;

/* Sums for kPixels pixels and one panel of outputs. `points` has one row of pointers per pixel, one per window position.
   Weights go window position, group of inputs, output, input in the group. */
template <class Isa, int Pixels>
void mix_panel(const std::uint8_t* const* points, int window, int groups, const typename Isa::Weight* weights,
               const std::int32_t* bias, std::int32_t* sums, int row) {
    constexpr int kVectors = Isa::kVectors, kLanes = Isa::kLanes;
    typename Isa::Sums total[Pixels][kVectors];
    for (int p = 0; p < Pixels; p++)
        for (int v = 0; v < kVectors; v++) total[p][v] = Isa::load(bias + v * kLanes);
    for (int w = 0; w < window; w++)
        for (int g = 0; g < groups; g++) {
#pragma GCC unroll 8
            for (int p = 0; p < Pixels; p++) {
                const auto inputs = Isa::spread(points[p * window + w] + g * Isa::kGroup);
#pragma GCC unroll 4
                for (int v = 0; v < kVectors; v++)
                    total[p][v] = Isa::add_products(total[p][v], inputs, weights + v * kLanes * Isa::kGroup);
            }
            weights += kPanel<Isa> * Isa::kGroup;
        }
    for (int p = 0; p < Pixels; p++)
        for (int v = 0; v < kVectors; v++) Isa::store(sums + p * row + v * kLanes, total[p][v]);
}

/* A convolution that mixes channels. `row` is the number of sums between two pixels. */
template <class Isa>
void mix(const std::uint8_t* const* points, int pixels, int window, int groups, int panels,
         const typename Isa::Weight* weights, const std::int32_t* bias, std::int32_t* sums, int row) {
    const std::size_t panel_size = std::size_t(window) * groups * kPanel<Isa> * Isa::kGroup;
    for (int k = 0; k < panels; k++) {
        const auto* panel = weights + k * panel_size;
        const auto* offset = bias + k * kPanel<Isa>;
        std::int32_t* to = sums + k * kPanel<Isa>;
        int p = 0;
        for (; p + Isa::kPixels <= pixels; p += Isa::kPixels)
            mix_panel<Isa, Isa::kPixels>(points + p * window, window, groups, panel, offset, to + p * row, row);
        for (; p < pixels; p++)
            mix_panel<Isa, 1>(points + p * window, window, groups, panel, offset, to + p * row, row);
    }
}

/* A convolution where every channel stays on its own. Weights come in pairs of window positions. */
template <class Isa>
void filter(const std::uint8_t* const* points, int pixels, int window, int channels, const std::int16_t* weights,
            const std::int32_t* bias, std::int32_t* sums, int row) {
    constexpr int kLanes = Isa::kLanes;
    const int pairs = (window + 1) / 2;
    for (int p = 0; p < pixels; p++, points += window, sums += row)
        for (int c = 0; c < channels; c += kLanes) {
            auto total = Isa::load(bias + c);
            const std::int16_t* pair_weights = weights + std::size_t(c) * pairs * 2;
            for (int k = 0; k < pairs; k++) {
                const std::uint8_t* first = points[2 * k] + c;
                const std::uint8_t* second = 2 * k + 1 < window ? points[2 * k + 1] + c : first;
                total = Isa::add_pairs(total, Isa::pair(first, second), pair_weights + k * kLanes * 2);
            }
            Isa::store(sums + c, total);
        }
}

/* Sixteen numbers at a time. GCC and Clang turn these types into the vectors of any processor. */
constexpr int kAtOnce = 16;
typedef float Reals __attribute__((vector_size(4 * kAtOnce)));
typedef std::int32_t Wholes __attribute__((vector_size(4 * kAtOnce)));
typedef std::uint8_t Bytes __attribute__((vector_size(kAtOnce)));

template <class Vector, class Number>
inline Vector load_numbers(const Number* from) {
    Vector vector;
    std::memcpy(&vector, from, sizeof(vector));
    return vector;
}

inline Reals clamp(Reals x, float low, float high) {
    const Reals lowest = low - Reals{}, highest = high - Reals{};
    x = x > lowest ? x : lowest;
    return x < highest ? x : highest;
}

/* Adding this number to a small one leaves its rounded value in the lowest bits. */
constexpr float kRounder = 12582912.0f;
constexpr std::int32_t kRounderBits = 0x4b400000;

inline Wholes rounded(Reals x) { return reinterpret_cast<Wholes>(x + kRounder) - kRounderBits; }

/* 1 / (1 + e^-x) from sums, products and one division. These round the same way on every processor, which the
   functions of math libraries do not. It is off by less than 0.0001. */
inline Reals sigmoid(Reals x) {
    constexpr float kLimit = 20.0f, kLog2E = 1.44269504f, kLn2 = 0.693147181f;
    constexpr float kFirst = 1.0005617f, kSecond = 0.5029641f, kThird = 0.1590007f;
    x = clamp(x, -kLimit, kLimit);
    const Wholes whole = rounded(x * -kLog2E);
    const Reals rest = -x - __builtin_convertvector(whole, Reals) * kLn2;
    const Reals series = 1.0f + rest * (kFirst + rest * (kSecond + rest * kThird));
    const Reals power = reinterpret_cast<Reals>(reinterpret_cast<Wholes>(series) + whole * (1 << 23));
    return 1.0f / (1.0f + power);
}

inline Bytes to_bytes(Reals x) { return __builtin_convertvector(rounded(clamp(x, 0.0f, 255.0f)), Bytes); }

/* Calls `make(k)` for every 16 bytes and writes them. It may read up to 15 numbers past the end. */
template <class Make>
void write_bytes(std::uint8_t* to, int count, Make make) {
    int k = 0;
    for (; k + kAtOnce <= count; k += kAtOnce) {
        const Bytes bytes = make(k);
        std::memcpy(to + k, &bytes, kAtOnce);
    }
    if (k == count) return;
    const Bytes last = make(k);
    std::memcpy(to + k, &last, count - k);
}

/* How the sums of a convolution become the bytes of the next tensor. */
struct Finish {
    std::vector<float> steps;     // the value of one unit of a sum
    std::vector<float> per_unit;  // bytes for a value of one
    std::vector<float> zeros;
};

template <bool Silu>
void finish(const std::int32_t* sums, const Finish& how, int count, std::uint8_t* to) {
    write_bytes(to, count, [&](int k) {
        Reals value = __builtin_convertvector(load_numbers<Wholes>(sums + k), Reals);
        value *= load_numbers<Reals>(&how.steps[k]);
        if constexpr (Silu) value *= sigmoid(value);
        return to_bytes(value * load_numbers<Reals>(&how.per_unit[k]) + load_numbers<Reals>(&how.zeros[k]));
    });
}

/* For each channel of a sum of two tensors: bytes for one byte of each, and what is left. */
struct Sum {
    std::vector<float> first, second, rest;
};

inline void add(const std::uint8_t* one, const std::uint8_t* other, const Sum& how, int count, std::uint8_t* to) {
    const auto reals = [](const std::uint8_t* from) { return __builtin_convertvector(load_numbers<Bytes>(from), Reals); };
    write_bytes(to, count, [&](int k) {
        const Reals first = reals(one + k) * load_numbers<Reals>(&how.first[k]);
        const Reals second = reals(other + k) * load_numbers<Reals>(&how.second[k]);
        return to_bytes(first + second + load_numbers<Reals>(&how.rest[k]));
    });
}

}  // namespace rve::kernels
