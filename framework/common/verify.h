// Copyright (c) 2026 CANN Test Benchmark. Licensed under CANN-2.0.
//
// verify.h - Header-only L2 / element-wise verification utilities.
//
// Compares an "actual" tensor against a "golden" tensor and produces a
// VerifyResult containing the L2 relative error ratio, the maximum
// absolute error, the number of failing elements and a pass/fail flag.
//
// Two overloads are provided:
//   - FP16 (uint16_t, IEEE 754 half) - values are decoded via HalfToFloat()
//   - FP32 (float)
//
// The header is intentionally dependency-light: it only relies on the C++
// standard headers <cmath>, <cstdint>, <cstdio> and the project's
// "golden_cpu.h" which is expected to expose:
//
//     float HalfToFloat(uint16_t h);
//
// Define VERIFY_SELF_TEST when compiling this header standalone to build a
// small self-test main().

#ifndef CANNBOT_FRAMEWORK_COMMON_VERIFY_H_
#define CANNBOT_FRAMEWORK_COMMON_VERIFY_H_

#include <cmath>
#include <cstdint>
#include <cstdio>

#include "golden_cpu.h"

namespace cannbot {
namespace verify {

using cannbot::golden::HalfToFloat;

struct VerifyResult {
    double  l2_ratio;     // ||actual-golden||_2 / ||golden||_2
    double  max_abs_err;  // max |actual_i - golden_i|
    int64_t fail_count;   // number of elements outside tolerance
    int64_t total;        // total number of elements
    bool    pass;         // fail_count == 0
};

namespace detail {

// Print up to the first `max_print` failing samples (index, golden, actual).
inline void PrintFailSamples(const double* golden_f, const double* actual_f,
                             int64_t n, double tol_ratio, double tol_abs,
                             int max_print = 3) {
    int printed = 0;
    for (int64_t i = 0; i < n && printed < max_print; ++i) {
        const double diff = std::fabs(actual_f[i] - golden_f[i]);
        const double tol  = std::fabs(golden_f[i]) * tol_ratio + tol_abs;
        if (diff > tol) {
            std::printf("  [FAIL] idx=%lld golden=%.6g actual=%.6g "
                        "|diff|=%.6g tol=%.6g\n",
                        static_cast<long long>(i),
                        golden_f[i], actual_f[i], diff, tol);
            ++printed;
        }
    }
}

// Core implementation working on already-decoded float values, parameterised
// by callable accessors so we don't need to materialise an intermediate
// buffer in the common FP32 case.
template <typename GoldenGet, typename ActualGet>
inline VerifyResult VerifyL2Impl(GoldenGet g, ActualGet a, int64_t n,
                                 double tol_ratio, double tol_abs) {
    VerifyResult r;
    r.l2_ratio    = 0.0;
    r.max_abs_err = 0.0;
    r.fail_count  = 0;
    r.total       = n;
    r.pass        = true;

    double sum_sq_diff   = 0.0;
    double sum_sq_golden = 0.0;

    int printed = 0;
    for (int64_t i = 0; i < n; ++i) {
        const double gv   = g(i);
        const double av   = a(i);
        const double diff = av - gv;
        const double ad   = std::fabs(diff);

        sum_sq_diff   += diff * diff;
        sum_sq_golden += gv * gv;

        if (ad > r.max_abs_err) {
            r.max_abs_err = ad;
        }

        const double tol = std::fabs(gv) * tol_ratio + tol_abs;
        if (ad > tol) {
            ++r.fail_count;
            if (printed < 3) {
                std::printf("  [FAIL] idx=%lld golden=%.6g actual=%.6g "
                            "|diff|=%.6g tol=%.6g\n",
                            static_cast<long long>(i),
                            gv, av, ad, tol);
                ++printed;
            }
        }
    }

    const double denom = std::sqrt(sum_sq_golden);
    r.l2_ratio = std::sqrt(sum_sq_diff) / (denom > 1e-10 ? denom : 1e-10);
    r.pass     = (r.fail_count == 0);
    return r;
}

}  // namespace detail

// FP32 overload.
inline VerifyResult VerifyL2(const float* golden, const float* actual,
                             int64_t n, double tol_ratio = 0.05,
                             double tol_abs = 0.01) {
    return detail::VerifyL2Impl(
        [golden](int64_t i) -> double { return static_cast<double>(golden[i]); },
        [actual](int64_t i) -> double { return static_cast<double>(actual[i]); },
        n, tol_ratio, tol_abs);
}

// FP16 overload - decodes via HalfToFloat() from golden_cpu.h.
inline VerifyResult VerifyL2(const uint16_t* golden, const uint16_t* actual,
                             int64_t n, double tol_ratio = 0.05,
                             double tol_abs = 0.01) {
    return detail::VerifyL2Impl(
        [golden](int64_t i) -> double {
            return static_cast<double>(HalfToFloat(golden[i]));
        },
        [actual](int64_t i) -> double {
            return static_cast<double>(HalfToFloat(actual[i]));
        },
        n, tol_ratio, tol_abs);
}

}  // namespace verify
}  // namespace cannbot

// ---------------------------------------------------------------------------
// Self-test - compile with: g++ -std=c++17 -DVERIFY_SELF_TEST verify.h -o vt
// ---------------------------------------------------------------------------
#ifdef VERIFY_SELF_TEST

#include <cstdlib>
#include <vector>

namespace {

using cannbot::verify::VerifyL2;
using cannbot::verify::VerifyResult;

// Minimal IEEE-754 binary32 -> binary16 encoder, used only by the FP16
// round-trip self-test. The production HalfToFloat() lives in golden_cpu.h.
inline uint16_t FloatToHalfForTest(float f) {
    uint32_t x;
    static_assert(sizeof(x) == sizeof(f), "size mismatch");
    std::memcpy(&x, &f, sizeof(x));
    const uint16_t sign = static_cast<uint16_t>((x >> 16) & 0x8000u);
    int32_t  exp  = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;

    if (exp >= 31) {  // overflow / NaN / Inf
        if (((x >> 23) & 0xFFu) == 0xFFu && mant != 0) {
            return static_cast<uint16_t>(sign | 0x7E00u);  // NaN
        }
        return static_cast<uint16_t>(sign | 0x7C00u);      // Inf
    }
    if (exp <= 0) {  // subnormal / underflow -> zero
        return sign;
    }
    return static_cast<uint16_t>(sign | (static_cast<uint16_t>(exp) << 10) |
                                 static_cast<uint16_t>(mant >> 13));
}

int CheckTrue(const char* name, bool cond) {
    std::printf("[%s] %s\n", cond ? " OK " : "FAIL", name);
    return cond ? 0 : 1;
}

}  // namespace

#include <cstring>

int main() {
    int failures = 0;
    const int64_t N = 1024;

    std::vector<float> golden(N);
    std::vector<float> actual(N);
    for (int64_t i = 0; i < N; ++i) {
        golden[i] = static_cast<float>(std::sin(0.01 * i) * 3.0);
    }

    // Test 1: identical inputs -> pass, l2_ratio ~ 0.
    {
        std::memcpy(actual.data(), golden.data(), N * sizeof(float));
        VerifyResult r = VerifyL2(golden.data(), actual.data(), N);
        std::printf("Test1 identical: l2=%.3e max=%.3e fail=%lld/%lld pass=%d\n",
                    r.l2_ratio, r.max_abs_err,
                    static_cast<long long>(r.fail_count),
                    static_cast<long long>(r.total), r.pass);
        failures += CheckTrue("Test1 pass==true",   r.pass);
        failures += CheckTrue("Test1 l2_ratio<1e-9", r.l2_ratio < 1e-9);
        failures += CheckTrue("Test1 fail_count==0", r.fail_count == 0);
    }

    // Test 2: small noise (0.01) -> within abs tolerance, expect pass.
    {
        std::srand(42);
        for (int64_t i = 0; i < N; ++i) {
            const float noise = (static_cast<float>(std::rand()) /
                                 static_cast<float>(RAND_MAX) - 0.5f) * 0.02f;
            actual[i] = golden[i] + noise;
        }
        VerifyResult r = VerifyL2(golden.data(), actual.data(), N);
        std::printf("Test2 small noise: l2=%.3e max=%.3e fail=%lld/%lld pass=%d\n",
                    r.l2_ratio, r.max_abs_err,
                    static_cast<long long>(r.fail_count),
                    static_cast<long long>(r.total), r.pass);
        failures += CheckTrue("Test2 pass==true", r.pass);
    }

    // Test 3: large noise (0.5) -> outside tolerance, expect fail.
    {
        std::srand(7);
        for (int64_t i = 0; i < N; ++i) {
            const float noise = (static_cast<float>(std::rand()) /
                                 static_cast<float>(RAND_MAX) - 0.5f) * 1.0f;
            actual[i] = golden[i] + noise;
        }
        VerifyResult r = VerifyL2(golden.data(), actual.data(), N);
        std::printf("Test3 large noise: l2=%.3e max=%.3e fail=%lld/%lld pass=%d\n",
                    r.l2_ratio, r.max_abs_err,
                    static_cast<long long>(r.fail_count),
                    static_cast<long long>(r.total), r.pass);
        failures += CheckTrue("Test3 pass==false",     !r.pass);
        failures += CheckTrue("Test3 fail_count>0",    r.fail_count > 0);
    }

    // Test 4: FP16 round-trip (float -> half -> float, compared as halves).
    {
        std::vector<uint16_t> hg(N), ha(N);
        for (int64_t i = 0; i < N; ++i) {
            hg[i] = FloatToHalfForTest(golden[i]);
            // Perturb by a tiny amount that survives the half quantisation
            // grid for these magnitudes.
            ha[i] = FloatToHalfForTest(golden[i] + 0.001f);
        }
        VerifyResult r = VerifyL2(hg.data(), ha.data(), N);
        std::printf("Test4 fp16 round-trip: l2=%.3e max=%.3e fail=%lld/%lld pass=%d\n",
                    r.l2_ratio, r.max_abs_err,
                    static_cast<long long>(r.fail_count),
                    static_cast<long long>(r.total), r.pass);
        failures += CheckTrue("Test4 pass==true", r.pass);
    }

    if (failures == 0) {
        std::printf("ALL PASS\n");
        return 0;
    }
    std::printf("FAIL: %d check(s) failed\n", failures);
    return 1;
}

#endif  // VERIFY_SELF_TEST

#endif  // CANNBOT_FRAMEWORK_COMMON_VERIFY_H_
