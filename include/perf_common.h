/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * perf_common.h
 * 性能测试公共工具：NPU 计时器、Kernel 执行验证、数据转换工具、
 * 统一命令行解析、ACL 初始化封装、数值正确性验证
 */

#ifndef PERF_COMMON_H
#define PERF_COMMON_H

#include <vector>
#include <string>
#include <sstream>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <fstream>
#include <getopt.h>
#include <dlfcn.h>
#include "acl/acl.h"

// ===================== ACL 错误检查宏 =====================

#define ACL_CHECK(call)                                                   \
    do {                                                                  \
        aclError _ret = (call);                                           \
        if (_ret != ACL_SUCCESS) {                                        \
            std::cerr << "[ERROR] " << #call << " failed, ret=" << _ret  \
                      << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
            return -1;                                                    \
        }                                                                 \
    } while (0)

#define ACL_CHECK_VOID(call)                                              \
    do {                                                                  \
        aclError _ret = (call);                                           \
        if (_ret != ACL_SUCCESS) {                                        \
            std::cerr << "[ERROR] " << #call << " failed, ret=" << _ret  \
                      << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
        }                                                                 \
    } while (0)

// ===================== Shape 工具函数 =====================

inline std::vector<int64_t> ParseShape(const std::string& s) {
    std::vector<int64_t> shape;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) {
            shape.push_back(std::stoll(item));
        }
    }
    return shape;
}

inline int64_t ShapeSize(const std::vector<int64_t>& shape) {
    int64_t size = 1;
    for (auto d : shape) size *= d;
    return size;
}

inline std::vector<int64_t> ComputeStrides(const std::vector<int64_t>& shape) {
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    return strides;
}

inline std::string ShapeToString(const std::vector<int64_t>& shape) {
    std::string result;
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i > 0) result += ",";
        result += std::to_string(shape[i]);
    }
    return result;
}

// ===================== 数据类型转换工具 =====================

inline uint16_t FloatToHalf(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(bits));
    uint32_t sign = (bits >> 31) & 0x1;
    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFF) - 127;
    uint32_t mant = bits & 0x7FFFFF;

    if (exp == 128) {
        return static_cast<uint16_t>((sign << 15) | 0x7C00 | (mant ? (mant >> 13) : 0));
    }
    if (exp < -14) {
        return static_cast<uint16_t>(sign << 15);
    }
    if (exp > 15) {
        return static_cast<uint16_t>((sign << 15) | 0x7C00);
    }

    uint16_t halfExp = static_cast<uint16_t>(exp + 15);
    uint16_t halfMant = static_cast<uint16_t>(mant >> 13);
    return static_cast<uint16_t>((sign << 15) | (halfExp << 10) | halfMant);
}

inline float HalfToFloat(uint16_t h) {
    uint32_t sign = (h >> 15) & 0x1;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;

    if (exp == 0) {
        if (mant == 0) {
            uint32_t f = sign << 31;
            float result;
            memcpy(&result, &f, sizeof(result));
            return result;
        } else {
            exp = 1;
            while ((mant & 0x400) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x3FF;
            exp += (-14 - exp + 127);
        }
    } else if (exp == 31) {
        uint32_t f = (sign << 31) | 0x7F800000 | (mant << 13);
        float result;
        memcpy(&result, &f, sizeof(result));
        return result;
    } else {
        exp = exp - 15 + 127;
    }

    uint32_t f = (sign << 31) | (exp << 23) | (mant << 13);
    float result;
    memcpy(&result, &f, sizeof(result));
    return result;
}

inline void GenerateRandomHalfData(uint16_t* data, int64_t size, unsigned int seed = 42, float range = 5.0f) {
    srand(seed);
    for (int64_t i = 0; i < size; ++i) {
        float t = static_cast<float>(rand()) / static_cast<float>(RAND_MAX);
        float val = -range + t * 2.0f * range;
        data[i] = FloatToHalf(val);
    }
}

inline void GenerateRandomFloatData(float* data, int64_t size, unsigned int seed = 42, float range = 5.0f) {
    srand(seed);
    for (int64_t i = 0; i < size; ++i) {
        float t = static_cast<float>(rand()) / static_cast<float>(RAND_MAX);
        data[i] = -range + t * 2.0f * range;
    }
}

// ===================== NPU 计时器 =====================

class NpuTimer {
public:
    explicit NpuTimer(aclrtStream stream) : stream_(stream), start_(nullptr), end_(nullptr) {
        aclrtCreateEvent(&start_);
        aclrtCreateEvent(&end_);
    }

    ~NpuTimer() {
        if (start_) aclrtDestroyEvent(start_);
        if (end_) aclrtDestroyEvent(end_);
    }

    void Start() { aclrtRecordEvent(start_, stream_); }
    void Stop() { aclrtRecordEvent(end_, stream_); }

    float ElapsedMs() {
        aclrtSynchronizeStream(stream_);
        float ms = 0.0f;
        aclrtEventElapsedTime(&ms, start_, end_);
        return ms;
    }

private:
    aclrtStream stream_;
    aclrtEvent start_;
    aclrtEvent end_;

    NpuTimer(const NpuTimer&) = delete;
    NpuTimer& operator=(const NpuTimer&) = delete;
};

// ===================== Kernel 执行验证 =====================

inline bool VerifyKernelExecutedFloat16(void* devOutput, size_t bytes, int64_t elems,
                                         aclrtStream stream, uint16_t marker = 0x7E00) {
    if (elems <= 0 || bytes == 0) return false;

    std::vector<uint16_t> hostData(elems);
    aclrtMemcpy(hostData.data(), bytes, devOutput, bytes, ACL_MEMCPY_DEVICE_TO_HOST);

    int64_t checkCount = std::min(elems, static_cast<int64_t>(100));
    int unchangedCount = 0;

    for (int64_t i = 0; i < checkCount; ++i) {
        if (hostData[i] == marker) {
            unchangedCount++;
        }
    }

    return (unchangedCount < checkCount);
}

inline bool VerifyKernelExecutedFloat32(void* devOutput, size_t bytes, int64_t elems,
                                         aclrtStream stream, float marker = 3.14159f) {
    if (elems <= 0 || bytes == 0) return false;

    std::vector<float> hostData(elems);
    aclrtMemcpy(hostData.data(), bytes, devOutput, bytes, ACL_MEMCPY_DEVICE_TO_HOST);

    int64_t checkCount = std::min(elems, static_cast<int64_t>(100));
    int unchangedCount = 0;

    for (int64_t i = 0; i < checkCount; ++i) {
        if (std::abs(hostData[i] - marker) < 1e-6f) {
            unchangedCount++;
        }
    }

    return (unchangedCount < checkCount);
}

inline void FillOutputMarkerFloat16(void* devOutput, size_t bytes, aclrtStream stream, uint16_t marker = 0x7E00) {
    int64_t elems = bytes / sizeof(uint16_t);
    std::vector<uint16_t> hostMarker(elems, marker);
    aclrtMemcpy(devOutput, bytes, hostMarker.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
}

inline void FillOutputMarkerFloat32(void* devOutput, size_t bytes, aclrtStream stream, float marker = 3.14159f) {
    int64_t elems = bytes / sizeof(float);
    std::vector<float> hostMarker(elems, marker);
    aclrtMemcpy(devOutput, bytes, hostMarker.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
}

// ===================== 统一命令行解析 =====================

struct BenchmarkConfig {
    std::string type = "both";    // custom / official / both
    int iterations = 100;
    int warmup = 10;
};

/**
 * 解析公共 benchmark 参数：-t/--type, -i/--iterations, -w/--warmup
 * 调用前需确保 optind 已正确设置。
 * 返回解析后的 BenchmarkConfig，optind 指向第一个非选项参数。
 */
inline BenchmarkConfig ParseBenchmarkArgs(int argc, char* argv[]) {
    BenchmarkConfig config;

    static struct option longOptions[] = {
        {"type",       required_argument, nullptr, 't'},
        {"iterations", required_argument, nullptr, 'i'},
        {"warmup",     required_argument, nullptr, 'w'},
        {"lib",        required_argument, nullptr, 'l'},
        {"help",       no_argument,       nullptr, 'h'},
        {nullptr,      0,                 nullptr,  0 }
    };

    int opt;
    optind = 1;  // 重置以从头解析

    while ((opt = getopt_long(argc, argv, "t:i:w:l:h", longOptions, nullptr)) != -1) {
        switch (opt) {
            case 't':
                config.type = optarg;
                if (config.type != "custom" && config.type != "official" && config.type != "both") {
                    std::cerr << "[ERROR] Invalid type: " << config.type
                              << ", must be custom|official|both" << std::endl;
                    std::exit(1);
                }
                break;
            case 'i':
                config.iterations = std::stoi(optarg);
                if (config.iterations <= 0) {
                    std::cerr << "[ERROR] iterations must be positive" << std::endl;
                    std::exit(1);
                }
                break;
            case 'w':
                config.warmup = std::stoi(optarg);
                if (config.warmup < 0) {
                    std::cerr << "[ERROR] warmup must be non-negative" << std::endl;
                    std::exit(1);
                }
                break;
            case 'l':
                // -l/--lib 由 GetCustomLibPath 处理，此处仅跳过
                break;
            case 'h':
                std::cout << "Usage: " << argv[0]
                          << " <shape_args...> [-t custom|official|both] [-i iterations] [-w warmup]"
                          << std::endl;
                std::exit(0);
                break;
            default:
                break;
        }
    }

    return config;
}

/**
 * 获取非选项参数（shape 相关的位置参数）
 * 在 ParseBenchmarkArgs 之后调用
 */
inline std::vector<std::string> GetPositionalArgs(int argc, char* argv[]) {
    std::vector<std::string> args;
    for (int i = optind; i < argc; ++i) {
        args.push_back(argv[i]);
    }
    return args;
}

// ===================== ACL 初始化封装 =====================

inline bool AclInit(int32_t deviceId = 0) {
    aclError ret = aclInit(nullptr);
    if (ret != ACL_SUCCESS) {
        std::cerr << "[ERROR] aclInit failed, ret=" << ret << std::endl;
        return false;
    }

    ret = aclrtSetDevice(deviceId);
    if (ret != ACL_SUCCESS) {
        std::cerr << "[ERROR] aclrtSetDevice(" << deviceId << ") failed, ret=" << ret << std::endl;
        aclFinalize();
        return false;
    }

    return true;
}

inline void AclFinalize(int32_t deviceId = 0) {
    aclrtResetDevice(deviceId);
    aclFinalize();
}

// ===================== 数值正确性验证 =====================

struct AccuracyResult {
    bool verified = false;
    double l2_ratio = 0.0;    // ‖custom - official‖₂ / ‖official‖₂
    double max_diff = 0.0;    // max |custom[i] - official[i]| (FP16 值域)
};

/**
 * 验证 FP16 数值正确性：比较两个 NPU 输出缓冲区
 * 将数据拷贝回 Host，计算 L2 相对误差和最大绝对差
 *
 * 判定标准：
 *   l2_ratio < 0.01 (1%) → verified = true
 *   l2_ratio < 0.05 (5%) → verified = true (但报告中标注警告)
 *   l2_ratio >= 0.05     → verified = false
 */
inline AccuracyResult VerifyAccuracyFp16(
    void* devCustom, void* devOfficial,
    int64_t elems, aclrtStream stream) {

    AccuracyResult result;
    if (elems <= 0 || !devCustom || !devOfficial) {
        result.verified = false;
        return result;
    }

    // 等待流完成
    aclrtSynchronizeStream(stream);

    size_t bytes = elems * sizeof(uint16_t);
    std::vector<uint16_t> hostCustom(elems);
    std::vector<uint16_t> hostOfficial(elems);

    aclrtMemcpy(hostCustom.data(), bytes, devCustom, bytes, ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtMemcpy(hostOfficial.data(), bytes, devOfficial, bytes, ACL_MEMCPY_DEVICE_TO_HOST);

    // 转换为 float 进行计算
    double l2Diff = 0.0;
    double l2Official = 0.0;
    double maxDiff = 0.0;

    for (int64_t i = 0; i < elems; ++i) {
        float c = HalfToFloat(hostCustom[i]);
        float o = HalfToFloat(hostOfficial[i]);
        double diff = static_cast<double>(c - o);
        l2Diff += diff * diff;
        l2Official += static_cast<double>(o) * static_cast<double>(o);
        double absDiff = std::abs(diff);
        if (absDiff > maxDiff) {
            maxDiff = absDiff;
        }
    }

    result.max_diff = maxDiff;

    if (l2Official < 1e-12) {
        // 官方输出全零，用绝对误差判定
        result.l2_ratio = std::sqrt(l2Diff);
        result.verified = (result.l2_ratio < 0.01);
    } else {
        result.l2_ratio = std::sqrt(l2Diff) / std::sqrt(l2Official);
        result.verified = (result.l2_ratio < 0.05);
    }

    return result;
}

/**
 * 验证 FP32 数值正确性
 */
inline AccuracyResult VerifyAccuracyFp32(
    void* devCustom, void* devOfficial,
    int64_t elems, aclrtStream stream) {

    AccuracyResult result;
    if (elems <= 0 || !devCustom || !devOfficial) {
        result.verified = false;
        return result;
    }

    aclrtSynchronizeStream(stream);

    size_t bytes = elems * sizeof(float);
    std::vector<float> hostCustom(elems);
    std::vector<float> hostOfficial(elems);

    aclrtMemcpy(hostCustom.data(), bytes, devCustom, bytes, ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtMemcpy(hostOfficial.data(), bytes, devOfficial, bytes, ACL_MEMCPY_DEVICE_TO_HOST);

    double l2Diff = 0.0;
    double l2Official = 0.0;
    double maxDiff = 0.0;

    for (int64_t i = 0; i < elems; ++i) {
        double diff = static_cast<double>(hostCustom[i] - hostOfficial[i]);
        l2Diff += diff * diff;
        l2Official += static_cast<double>(hostOfficial[i]) * static_cast<double>(hostOfficial[i]);
        double absDiff = std::abs(diff);
        if (absDiff > maxDiff) {
            maxDiff = absDiff;
        }
    }

    result.max_diff = maxDiff;

    if (l2Official < 1e-12) {
        result.l2_ratio = std::sqrt(l2Diff);
        result.verified = (result.l2_ratio < 0.001);
    } else {
        result.l2_ratio = std::sqrt(l2Diff) / std::sqrt(l2Official);
        result.verified = (result.l2_ratio < 0.01);
    }

    return result;
}

// ===================== JSON 输出工具 =====================

/** 旧版 JSON 输出（向后兼容） */
inline void PrintPerfJson(const std::string& opName, const std::string& shape, int64_t elems,
                          double avg_ms, double min_ms, double max_ms,
                          double first_call_ms, double gflops, bool kernel_verified,
                          int64_t iters, const std::string& opType = "custom") {
    std::cout << "{"
              << "\"op_name\":\"" << opName << "\","
              << "\"shape\":\"" << shape << "\","
              << "\"elems\":" << elems << ","
              << "\"avg_ms\":" << std::fixed << std::setprecision(4) << avg_ms << ","
              << "\"min_ms\":" << std::fixed << std::setprecision(4) << min_ms << ","
              << "\"max_ms\":" << std::fixed << std::setprecision(4) << max_ms << ","
              << "\"first_call_ms\":" << std::fixed << std::setprecision(4) << first_call_ms << ","
              << "\"iters\":" << iters << ","
              << "\"gflops\":" << std::fixed << std::setprecision(2) << gflops << ","
              << "\"kernel_verified\":" << (kernel_verified ? "true" : "false") << ","
              << "\"op_type\":\"" << opType << "\""
              << "}" << std::endl;
}

/** 增强版 JSON 输出（含 project、warmup、accuracy 字段） */
inline void PrintPerfJsonEx(
    const std::string& opName, const std::string& project,
    const std::string& shape, int64_t elems,
    double avg_ms, double min_ms, double max_ms, double first_call_ms,
    double gflops, bool kernel_verified,
    const AccuracyResult& accuracy,
    int64_t iters, int64_t warmup,
    const std::string& opType) {

    std::cout << "{"
              << "\"op_name\":\"" << opName << "\","
              << "\"project\":\"" << project << "\","
              << "\"shape\":\"" << shape << "\","
              << "\"elems\":" << elems << ","
              << "\"avg_ms\":" << std::fixed << std::setprecision(4) << avg_ms << ","
              << "\"min_ms\":" << std::fixed << std::setprecision(4) << min_ms << ","
              << "\"max_ms\":" << std::fixed << std::setprecision(4) << max_ms << ","
              << "\"first_call_ms\":" << std::fixed << std::setprecision(4) << first_call_ms << ","
              << "\"iters\":" << iters << ","
              << "\"warmup\":" << warmup << ","
              << "\"gflops\":" << std::fixed << std::setprecision(2) << gflops << ","
              << "\"kernel_verified\":" << (kernel_verified ? "true" : "false") << ","
              << "\"accuracy_verified\":" << (accuracy.verified ? "true" : "false") << ","
              << "\"accuracy_l2_ratio\":" << std::fixed << std::setprecision(6) << accuracy.l2_ratio << ","
              << "\"op_type\":\"" << opType << "\""
              << "}" << std::endl;
}

// ===================== 动态加载自定义算子库 =====================

/**
 * 通过 dlopen 加载自定义算子的 libcust_opapi.so
 * 解决自定义 API 与官方 API 符号同名冲突的问题
 *
 * 用法:
 *   void* handle = LoadCustomOpLib("/path/to/libcust_opapi.so");
 *   auto fnGetWs = GetCustomSymbol<aclnnStatus(*)(...)>(handle, "aclnnGeluGetWorkspaceSize");
 *   auto fnExec  = GetCustomSymbol<aclnnStatus(*)(...)>(handle, "aclnnGelu");
 *   if (fnGetWs && fnExec) { ... }
 *   UnloadCustomOpLib(handle);
 */
inline void* LoadCustomOpLib(const std::string& libPath) {
    void* handle = dlopen(libPath.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
        std::cerr << "[WARN] Failed to load custom op library: " << libPath
                  << "\n       dlerror: " << dlerror() << std::endl;
    }
    return handle;
}

template<typename FuncPtr>
inline FuncPtr GetCustomSymbol(void* handle, const char* symbolName) {
    if (!handle) return nullptr;
    void* sym = dlsym(handle, symbolName);
    if (!sym) {
        std::cerr << "[WARN] Symbol not found: " << symbolName
                  << " dlerror: " << dlerror() << std::endl;
    }
    return reinterpret_cast<FuncPtr>(sym);
}

inline void UnloadCustomOpLib(void* handle) {
    if (handle) {
        dlclose(handle);
    }
}

/**
 * 从环境变量 CUSTOM_OP_LIB 获取自定义算子库路径
 * 或从命令行 -l/--lib 参数获取
 */
inline std::string GetCustomLibPath(int argc, char* argv[]) {
    // 先检查 -l 参数
    for (int i = 1; i < argc - 1; ++i) {
        if ((std::string(argv[i]) == "-l" || std::string(argv[i]) == "--lib") && i + 1 < argc) {
            return argv[i + 1];
        }
    }
    // 再检查环境变量
    const char* envPath = std::getenv("CUSTOM_OP_LIB");
    if (envPath && envPath[0] != '\0') {
        return envPath;
    }
    return "";
}

#endif  // PERF_COMMON_H
