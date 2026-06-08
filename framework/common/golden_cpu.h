// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// Licensed under the CANN-2.0 License.
//
// golden_cpu.h — CPU-side FP32 golden reference implementations.
//
// This header is intentionally standalone: it pulls in only the C/C++ standard
// library and has no dependency on any NPU / ACL / CANN runtime. It is meant to
// be included by both NPU-side benchmark code (for precision comparison) and by
// pure-host unit tests that need a deterministic reference.
//
// Self-test:
//   g++ -DGOLDEN_CPU_SELF_TEST -x c++ -o test_golden framework/common/golden_cpu.h -lm
//   ./test_golden

#ifndef CANNBOT_FRAMEWORK_COMMON_GOLDEN_CPU_H_
#define CANNBOT_FRAMEWORK_COMMON_GOLDEN_CPU_H_

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace cannbot {
namespace golden {

// ---------------------------------------------------------------------------
// Element-wise activation goldens (FP32)
// ---------------------------------------------------------------------------

// SiLU / Swish: y = x / (1 + exp(-x))
inline void silu_golden(const float* x, float* y, int64_t n) {
    for (int64_t i = 0; i < n; ++i) {
        const float v = x[i];
        y[i] = v / (1.0f + std::exp(-v));
    }
}

// GELU (tanh approximation, the variant most NPU kernels target):
//   y = 0.5 * x * (1 + tanh( sqrt(2/pi) * (x + 0.044715 * x^3) ))
inline void gelu_golden(const float* x, float* y, int64_t n) {
    // sqrt(2 / pi)
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoeff       = 0.044715f;
    for (int64_t i = 0; i < n; ++i) {
        const float v   = x[i];
        const float v3  = v * v * v;
        const float arg = kSqrt2OverPi * (v + kCoeff * v3);
        y[i] = 0.5f * v * (1.0f + std::tanh(arg));
    }
}

// ReLU: y = max(0, x)
inline void relu_golden(const float* x, float* y, int64_t n) {
    for (int64_t i = 0; i < n; ++i) {
        y[i] = x[i] > 0.0f ? x[i] : 0.0f;
    }
}

// ---------------------------------------------------------------------------
// Forward declarations (not yet implemented)
// ---------------------------------------------------------------------------

// Row-major matrix multiply: C[M,N] = A[M,K] * B[K,N]
// Uses double accumulator internally for tighter precision when callers
// later compare results that came from FP16 hardware paths.
inline void matmul_golden(const float* a, const float* b, float* c,
                          int64_t M, int64_t K, int64_t N) {
    for (int64_t i = 0; i < M; ++i) {
        for (int64_t j = 0; j < N; ++j) {
            double sum = 0.0;
            for (int64_t k = 0; k < K; ++k) {
                sum += static_cast<double>(a[i * K + k]) *
                       static_cast<double>(b[k * N + j]);
            }
            c[i * N + j] = static_cast<float>(sum);
        }
    }
}

// LayerNorm over the last axis of length `dim`.
// Total elements: n  (must be divisible by dim).
// For each sample of length `dim`:
//   mu  = mean(x)
//   var = mean((x - mu)^2)
//   y   = (x - mu) / sqrt(var + eps) * gamma + beta
// eps = 1e-5 (matches PyTorch / aclnnLayerNorm default).
inline void layernorm_golden(const float* x, const float* gamma, const float* beta,
                             float* y, int64_t n, int64_t dim) {
    constexpr float eps = 1e-5f;
    if (dim <= 0) return;
    const int64_t rows = n / dim;
    for (int64_t r = 0; r < rows; ++r) {
        const float* xr = x + r * dim;
        float*       yr = y + r * dim;

        // mean
        double sum = 0.0;
        for (int64_t i = 0; i < dim; ++i) sum += xr[i];
        const float mu = static_cast<float>(sum / static_cast<double>(dim));

        // variance
        double sum_sq = 0.0;
        for (int64_t i = 0; i < dim; ++i) {
            const double d = static_cast<double>(xr[i]) - static_cast<double>(mu);
            sum_sq += d * d;
        }
        const float var    = static_cast<float>(sum_sq / static_cast<double>(dim));
        const float inv_std = 1.0f / std::sqrt(var + eps);

        for (int64_t i = 0; i < dim; ++i) {
            const float norm = (xr[i] - mu) * inv_std;
            yr[i] = norm * gamma[i] + beta[i];
        }
    }
}

// ---------------------------------------------------------------------------
// half <-> float conversions (standard IEEE 754 binary16)
// ---------------------------------------------------------------------------

// Decode an IEEE 754 binary16 value into binary32. Handles normals,
// subnormals, zero, infinity, and NaN.
inline float HalfToFloat(uint16_t h) {
    uint32_t sign     = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exponent = (h & 0x7C00u) >> 10;
    uint32_t mantissa = (h & 0x03FFu);
    uint32_t result;
    if (exponent == 0) {
        if (mantissa == 0) {
            // +/- zero
            result = sign;
        } else {
            // Subnormal: normalize.
            exponent = 1;
            while (!(mantissa & 0x400u)) {
                mantissa <<= 1;
                exponent--;
            }
            mantissa &= 0x3FFu;
            result = sign | ((127 - 15 - exponent) << 23) | (mantissa << 13);
        }
    } else if (exponent == 0x1F) {
        // Inf / NaN
        result = sign | 0x7F800000u | (mantissa << 13);
    } else {
        // Normal
        exponent = 127 - 15 + exponent;
        result = sign | (exponent << 23) | (mantissa << 13);
    }
    float f;
    std::memcpy(&f, &result, sizeof(f));
    return f;
}

// Encode a binary32 value into IEEE 754 binary16 using round-to-nearest-even.
// Handles overflow (-> Inf), underflow (-> subnormal/zero), and NaN.
inline uint16_t FloatToHalf(float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(bits));

    const uint16_t sign      = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    const int32_t  exponent  = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    const uint32_t mantissa  = bits & 0x007FFFFFu;

    // NaN / Inf
    if (((bits >> 23) & 0xFFu) == 0xFFu) {
        if (mantissa == 0) {
            // Inf
            return static_cast<uint16_t>(sign | 0x7C00u);
        }
        // NaN — preserve a non-zero mantissa and quiet bit.
        uint16_t m16 = static_cast<uint16_t>(mantissa >> 13);
        if (m16 == 0) m16 = 1;
        return static_cast<uint16_t>(sign | 0x7C00u | m16);
    }

    if (exponent >= 0x1F) {
        // Overflow -> Inf
        return static_cast<uint16_t>(sign | 0x7C00u);
    }

    if (exponent <= 0) {
        // Subnormal or underflow to zero.
        if (exponent < -10) {
            return sign;  // too small even for the smallest subnormal
        }
        // Add the implicit leading 1, then shift into subnormal range with RNE.
        uint32_t m = mantissa | 0x00800000u;
        const int shift = 14 - exponent;  // 14 = 13 + 1
        const uint32_t round_bit = 1u << (shift - 1);
        const uint32_t lsb       = 1u << shift;
        const uint32_t rounded   = m + round_bit;
        // Round-to-nearest-even: if exactly halfway and result is odd, round down.
        uint32_t m_half;
        if ((m & ((lsb << 1) - 1)) == round_bit) {
            // Exactly halfway — pick the even neighbor.
            m_half = (rounded & ~lsb) >> shift;
        } else {
            m_half = rounded >> shift;
        }
        return static_cast<uint16_t>(sign | m_half);
    }

    // Normal range. Round mantissa from 23 bits to 10 bits (RNE).
    const uint32_t round_bit = 0x00001000u;       // bit 12
    const uint32_t lsb       = 0x00002000u;       // bit 13 (kept LSB of half)
    const uint32_t m_plus    = mantissa + round_bit;
    uint32_t m10;
    uint32_t exp16 = static_cast<uint32_t>(exponent);
    if ((mantissa & 0x00001FFFu) == round_bit) {
        // Exactly halfway — round to even.
        m10 = (m_plus & ~lsb) >> 13;
    } else {
        m10 = m_plus >> 13;
    }
    // The rounding may have overflowed into the exponent.
    if (m10 & 0x0400u) {
        m10 = 0;
        exp16 += 1;
        if (exp16 >= 0x1F) {
            return static_cast<uint16_t>(sign | 0x7C00u);  // overflow to Inf
        }
    }
    return static_cast<uint16_t>(sign | (exp16 << 10) | (m10 & 0x03FFu));
}

}  // namespace golden
}  // namespace cannbot

#endif  // CANNBOT_FRAMEWORK_COMMON_GOLDEN_CPU_H_

// ===========================================================================
// Self-test (compile with -DGOLDEN_CPU_SELF_TEST)
// ===========================================================================
#ifdef GOLDEN_CPU_SELF_TEST

#include <cstdio>
#include <cstdlib>

namespace {

int g_failures = 0;

inline bool ApproxEq(float a, float b, float tol) {
    const float diff = std::fabs(a - b);
    return diff <= tol;
}

#define EXPECT_NEAR(actual, expected, tol, label)                              \
    do {                                                                       \
        const float _a = (actual);                                             \
        const float _e = (expected);                                           \
        if (!ApproxEq(_a, _e, (tol))) {                                        \
            std::printf("FAIL [%s]: got %.6f, expected %.6f (tol %g)\n",       \
                        (label), _a, _e, (double)(tol));                       \
            ++g_failures;                                                      \
        }                                                                      \
    } while (0)

}  // namespace

int main() {
    using namespace cannbot::golden;

    // ---- silu ----
    {
        const float x[2] = {1.0f, -1.0f};
        float       y[2] = {0.0f, 0.0f};
        silu_golden(x, y, 2);
        EXPECT_NEAR(y[0],  0.7310586f, 1e-4f, "silu(1.0)");
        EXPECT_NEAR(y[1], -0.2689414f, 1e-4f, "silu(-1.0)");
    }

    // ---- gelu (tanh approx) ----
    {
        const float x[2] = {1.0f, 0.0f};
        float       y[2] = {0.0f, 0.0f};
        gelu_golden(x, y, 2);
        EXPECT_NEAR(y[0], 0.8411920f, 1e-3f, "gelu(1.0)");
        EXPECT_NEAR(y[1], 0.0f,       1e-6f, "gelu(0.0)");
    }

    // ---- relu ----
    {
        const float x[2] = {-1.0f, 2.0f};
        float       y[2] = {0.0f, 0.0f};
        relu_golden(x, y, 2);
        EXPECT_NEAR(y[0], 0.0f, 0.0f, "relu(-1.0)");
        EXPECT_NEAR(y[1], 2.0f, 0.0f, "relu(2.0)");
    }

    // ---- half <-> float round-trip ----
    {
        const float    f0 = 1.5f;
        const uint16_t h  = FloatToHalf(f0);
        const float    f1 = HalfToFloat(h);
        EXPECT_NEAR(f1, 1.5f, 1e-6f, "half-roundtrip(1.5)");

        // A few extra sanity checks (zero, negative, small).
        EXPECT_NEAR(HalfToFloat(FloatToHalf( 0.0f)),  0.0f,    1e-6f, "rt(0.0)");
        EXPECT_NEAR(HalfToFloat(FloatToHalf(-2.5f)), -2.5f,    1e-6f, "rt(-2.5)");
        EXPECT_NEAR(HalfToFloat(FloatToHalf( 0.125f)), 0.125f, 1e-6f, "rt(0.125)");
    }

    if (g_failures == 0) {
        std::printf("ALL PASS\n");
        return 0;
    }
    std::printf("%d test(s) FAILED\n", g_failures);
    return 1;
}

#endif  // GOLDEN_CPU_SELF_TEST
