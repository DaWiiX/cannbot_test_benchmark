/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 *
 * perf_matmul.cpp
 * Matmul 算子性能测试程序 - 支持自定义 API 和官方 API 直调对比
 *
 * 用法: perf_matmul <M> <K> <N> [-t custom|official|both] [-i N] [-w N] [-l /path/to/libcust_opapi.so]
 * 示例: perf_matmul 1024 1024 1024 -t both -l /path/to/matmul/libcust_opapi.so
 *
 * 自定义 API 通过 dlopen 动态加载
 */

#include <iostream>
#include <vector>
#include <string>
#include <cmath>
#include <algorithm>

#include "acl/acl.h"
#include "aclnnop/aclnn_matmul.h"
#include "perf_common.h"

// 自定义 API 函数指针类型
using MatmulCustomGetWsFn = aclnnStatus(*)(const aclTensor*, const aclTensor*, const aclTensor*, uint64_t*, aclOpExecutor**);
using MatmulCustomExecFn  = aclnnStatus(*)(void*, uint64_t, aclOpExecutor*, aclrtStream);

int main(int argc, char* argv[]) {
    if (argc < 4) {
        std::cerr << "Usage: " << argv[0] << " <M> <K> <N> [-t custom|official|both] [-i N] [-w N]"
                  << std::endl;
        return 1;
    }

    int64_t M = std::stoll(argv[1]);
    int64_t K = std::stoll(argv[2]);
    int64_t N = std::stoll(argv[3]);

    // 重构 argv 以便 ParseBenchmarkArgs 解析位置参数之后的选项
    std::vector<char*> args;
    args.push_back(argv[0]);
    for (int i = 4; i < argc; ++i) {
        args.push_back(argv[i]);
    }
    int newArgc = static_cast<int>(args.size());

    BenchmarkConfig config = ParseBenchmarkArgs(newArgc, args.data());

    // 加载自定义算子库
    void* customLib = nullptr;
    MatmulCustomGetWsFn customGetWs = nullptr;
    MatmulCustomExecFn  customExec  = nullptr;

    std::string libPath = GetCustomLibPath(newArgc, args.data());
    if ((config.type == "custom" || config.type == "both") && !libPath.empty()) {
        customLib = LoadCustomOpLib(libPath);
        if (customLib) {
            customGetWs = GetCustomSymbol<MatmulCustomGetWsFn>(customLib, "aclnnMatmulCustomGetWorkspaceSize");
            customExec  = GetCustomSymbol<MatmulCustomExecFn>(customLib, "aclnnMatmulCustom");
            if (!customGetWs || !customExec) {
                std::cerr << "[WARN] Custom API symbols not found, will skip custom test" << std::endl;
                customLib = nullptr;
            }
        }
    } else if (config.type == "custom" || config.type == "both") {
        std::cerr << "[WARN] No custom op library specified (use -l or CUSTOM_OP_LIB env), "
                  << "will skip custom test" << std::endl;
    }

    int64_t elemsA = M * K;
    int64_t elemsB = K * N;
    int64_t elemsC = M * N;

    // ACL 初始化
    if (!AclInit(0)) return 1;
    aclrtStream stream = nullptr;
    ACL_CHECK(aclrtCreateStream(&stream));

    // 生成输入数据
    size_t bytesA = elemsA * sizeof(uint16_t);
    size_t bytesB = elemsB * sizeof(uint16_t);
    size_t bytesC = elemsC * sizeof(uint16_t);

    std::vector<uint16_t> hostA(elemsA);
    std::vector<uint16_t> hostB(elemsB);
    GenerateRandomHalfData(hostA.data(), elemsA, 42, 1.0f);
    GenerateRandomHalfData(hostB.data(), elemsB, 43, 1.0f);

    // 分配 NPU 内存
    void* devA = nullptr;
    void* devB = nullptr;
    void* devCCustom = nullptr;
    void* devCOfficial = nullptr;

    aclrtMalloc(&devA, bytesA, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&devB, bytesB, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&devCCustom, bytesC, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&devCOfficial, bytesC, ACL_MEM_MALLOC_HUGE_FIRST);

    aclrtMemcpy(devA, bytesA, hostA.data(), bytesA, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(devB, bytesB, hostB.data(), bytesB, ACL_MEMCPY_HOST_TO_DEVICE);

    // 创建 aclTensor
    std::vector<int64_t> shapeA = {M, K};
    std::vector<int64_t> shapeB = {K, N};
    std::vector<int64_t> shapeC = {M, N};

    auto stridesA = ComputeStrides(shapeA);
    auto stridesB = ComputeStrides(shapeB);
    auto stridesC = ComputeStrides(shapeC);

    aclTensor* tensorA = aclCreateTensor(shapeA.data(), shapeA.size(), ACL_FLOAT16,
                                         stridesA.data(), 0, ACL_FORMAT_ND,
                                         shapeA.data(), shapeA.size(), devA);
    aclTensor* tensorB = aclCreateTensor(shapeB.data(), shapeB.size(), ACL_FLOAT16,
                                         stridesB.data(), 0, ACL_FORMAT_ND,
                                         shapeB.data(), shapeB.size(), devB);
    aclTensor* tensorCCustom = aclCreateTensor(shapeC.data(), shapeC.size(), ACL_FLOAT16,
                                               stridesC.data(), 0, ACL_FORMAT_ND,
                                               shapeC.data(), shapeC.size(), devCCustom);
    aclTensor* tensorCOfficial = aclCreateTensor(shapeC.data(), shapeC.size(), ACL_FLOAT16,
                                                 stridesC.data(), 0, ACL_FORMAT_ND,
                                                 shapeC.data(), shapeC.size(), devCOfficial);

    int8_t cubeMathType = 1;  // ALLOW_FP32_DOWN_PRECISION
    std::string shapeStr = "M" + std::to_string(M) + "xK" + std::to_string(K) + "xN" + std::to_string(N);

    auto runTest = [&](bool useCustom) -> void {
        std::string opType = useCustom ? "custom" : "official";
        void* devC = useCustom ? devCCustom : devCOfficial;
        aclTensor* tensorC = useCustom ? tensorCCustom : tensorCOfficial;

        FillOutputMarkerFloat16(devC, bytesC, stream);

        // 预热
        for (int w = 0; w < config.warmup; ++w) {
            uint64_t wsSize = 0;
            aclOpExecutor* executor = nullptr;

            if (useCustom) {
                customGetWs(tensorA, tensorB, tensorC, &wsSize, &executor);
            } else {
                aclnnMatmulGetWorkspaceSize(tensorA, tensorB, tensorC, cubeMathType, &wsSize, &executor);
            }

            void* workspace = nullptr;
            if (wsSize > 0) aclrtMalloc(&workspace, wsSize, ACL_MEM_MALLOC_HUGE_FIRST);

            if (useCustom) {
                customExec(workspace, wsSize, executor, stream);
            } else {
                aclnnMatmul(workspace, wsSize, executor, stream);
            }
            aclrtSynchronizeStream(stream);
            if (workspace) aclrtFree(workspace);
        }

        // 正式测量
        std::vector<double> latencies;
        double firstCallMs = 0.0;
        NpuTimer timer(stream);

        for (int i = 0; i < config.iterations; ++i) {
            uint64_t wsSize = 0;
            aclOpExecutor* executor = nullptr;

            if (useCustom) {
                customGetWs(tensorA, tensorB, tensorC, &wsSize, &executor);
            } else {
                aclnnMatmulGetWorkspaceSize(tensorA, tensorB, tensorC, cubeMathType, &wsSize, &executor);
            }

            void* workspace = nullptr;
            if (wsSize > 0) aclrtMalloc(&workspace, wsSize, ACL_MEM_MALLOC_HUGE_FIRST);

            timer.Start();
            if (useCustom) {
                customExec(workspace, wsSize, executor, stream);
            } else {
                aclnnMatmul(workspace, wsSize, executor, stream);
            }
            timer.Stop();

            float ms = timer.ElapsedMs();
            if (i == 0) {
                firstCallMs = ms;
            } else {
                latencies.push_back(ms);
            }

            if (workspace) aclrtFree(workspace);
        }

        bool kernelVerified = VerifyKernelExecutedFloat16(devC, bytesC, elemsC, stream);

        double sum = 0.0, min_lat = latencies.empty() ? 0.0 : latencies[0],
               max_lat = latencies.empty() ? 0.0 : latencies[0];
        for (auto ms : latencies) {
            sum += ms;
            if (ms < min_lat) min_lat = ms;
            if (ms > max_lat) max_lat = ms;
        }
        double avg_ms = latencies.empty() ? 0.0 : sum / latencies.size();

        double total_ops = 2.0 * M * N * K;
        double gflops = (avg_ms > 0) ? (total_ops / 1e9) / (avg_ms / 1e3) : 0.0;

        AccuracyResult acc{};
        PrintPerfJsonEx("matmul", "", shapeStr, elemsC, avg_ms, min_lat, max_lat,
                        firstCallMs, gflops, kernelVerified, acc,
                        config.iterations, config.warmup, opType);
    };

    if ((config.type == "custom" || config.type == "both") && customLib) {
        runTest(true);
    }
    if (config.type == "official" || config.type == "both") {
        runTest(false);
    }

    if (config.type == "both" && customLib) {
        AccuracyResult acc = VerifyAccuracyFp16(devCCustom, devCOfficial, elemsC, stream);
        std::cerr << "[ACCURACY] matmul L2_ratio=" << std::fixed << std::setprecision(6)
                  << acc.l2_ratio << " max_diff=" << acc.max_diff
                  << " verified=" << (acc.verified ? "true" : "false") << std::endl;
    }

    if (tensorA) aclDestroyTensor(tensorA);
    if (tensorB) aclDestroyTensor(tensorB);
    if (tensorCCustom) aclDestroyTensor(tensorCCustom);
    if (tensorCOfficial) aclDestroyTensor(tensorCOfficial);
    if (devA) aclrtFree(devA);
    if (devB) aclrtFree(devB);
    if (devCCustom) aclrtFree(devCCustom);
    if (devCOfficial) aclrtFree(devCOfficial);
    aclrtDestroyStream(stream);
    UnloadCustomOpLib(customLib);
    AclFinalize(0);

    return 0;
}
