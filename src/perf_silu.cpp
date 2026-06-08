/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 *
 * perf_silu.cpp
 * Silu (Swish) 算子性能测试程序 - 支持自定义 API 和官方 API 直调对比
 *
 * 用法: perf_silu <shape> [-t custom|official|both] [-i N] [-w N] [-l /path/to/libcust_opapi.so]
 * 示例: perf_silu "67108864" -t both -l /path/to/silu/libcust_opapi.so
 *
 * 自定义 API 通过 dlopen 动态加载，避免与官方 aclnnSilu 符号冲突
 */

#include <iostream>
#include <vector>
#include <string>
#include <cmath>
#include <algorithm>

#include "acl/acl.h"
#include "aclnnop/aclnn_silu.h"
#include "perf_common.h"

// 自定义 API 函数指针类型
using SiluGetWsFn = aclnnStatus(*)(const aclTensor*, aclTensor*, uint64_t*, aclOpExecutor**);
using SiluExecFn  = aclnnStatus(*)(void*, uint64_t, aclOpExecutor*, aclrtStream);

int main(int argc, char* argv[]) {
    BenchmarkConfig config = ParseBenchmarkArgs(argc, argv);
    auto posArgs = GetPositionalArgs(argc, argv);

    // 过滤掉 -l 参数，获取纯位置参数
    std::vector<std::string> shapeArgs;
    for (size_t i = 0; i < posArgs.size(); ++i) {
        if (posArgs[i] == "-l" || posArgs[i] == "--lib") {
            ++i;  // 跳过 lib 路径
            continue;
        }
        shapeArgs.push_back(posArgs[i]);
    }

    if (shapeArgs.empty()) {
        std::cerr << "Usage: " << argv[0]
                  << " <shape> [-t custom|official|both] [-i N] [-w N] [-l libpath]"
                  << std::endl;
        return 1;
    }

    auto shape = ParseShape(shapeArgs[0]);
    int64_t totalElems = ShapeSize(shape);

    if (totalElems == 0) {
        AccuracyResult emptyAcc{};
        PrintPerfJsonEx("silu", "", shapeArgs[0], 0, 0, 0, 0, 0, 0, false, emptyAcc,
                        config.iterations, config.warmup, "custom");
        return 0;
    }

    // 加载自定义算子库
    void* customLib = nullptr;
    SiluGetWsFn customGetWs = nullptr;
    SiluExecFn  customExec  = nullptr;

    std::string libPath = GetCustomLibPath(argc, argv);
    if ((config.type == "custom" || config.type == "both") && !libPath.empty()) {
        customLib = LoadCustomOpLib(libPath);
        if (customLib) {
            customGetWs = GetCustomSymbol<SiluGetWsFn>(customLib, "aclnnSiluGetWorkspaceSize");
            customExec  = GetCustomSymbol<SiluExecFn>(customLib, "aclnnSilu");
            if (!customGetWs || !customExec) {
                std::cerr << "[WARN] Custom API symbols not found, will skip custom test" << std::endl;
                customLib = nullptr;
            }
        }
    } else if (config.type == "custom" || config.type == "both") {
        std::cerr << "[WARN] No custom op library specified (use -l or CUSTOM_OP_LIB env), "
                  << "will skip custom test" << std::endl;
    }

    // ACL 初始化
    if (!AclInit(0)) return 1;
    aclrtStream stream = nullptr;
    ACL_CHECK(aclrtCreateStream(&stream));

    // 生成输入数据
    size_t dataBytes = totalElems * sizeof(uint16_t);
    std::vector<uint16_t> hostInput(totalElems);
    GenerateRandomHalfData(hostInput.data(), totalElems);

    // 分配 NPU 内存
    void* devInput = nullptr;
    void* devOutputCustom = nullptr;
    void* devOutputOfficial = nullptr;

    aclrtMalloc(&devInput, dataBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&devOutputCustom, dataBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&devOutputOfficial, dataBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemcpy(devInput, dataBytes, hostInput.data(), dataBytes, ACL_MEMCPY_HOST_TO_DEVICE);

    // 创建 aclTensor
    auto strides = ComputeStrides(shape);
    aclTensor* tensorInput = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT16,
                                              strides.data(), 0, ACL_FORMAT_ND,
                                              shape.data(), shape.size(), devInput);
    aclTensor* tensorOutputCustom = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT16,
                                                     strides.data(), 0, ACL_FORMAT_ND,
                                                     shape.data(), shape.size(), devOutputCustom);
    aclTensor* tensorOutputOfficial = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT16,
                                                       strides.data(), 0, ACL_FORMAT_ND,
                                                       shape.data(), shape.size(), devOutputOfficial);

    constexpr double FLOPS_PER_ELEM = 8.0;

    auto runTest = [&](bool useCustom) -> void {
        std::string opType = useCustom ? "custom" : "official";
        void* devOutput = useCustom ? devOutputCustom : devOutputOfficial;
        aclTensor* tensorOutput = useCustom ? tensorOutputCustom : tensorOutputOfficial;

        FillOutputMarkerFloat16(devOutput, dataBytes, stream);

        // 预热
        for (int w = 0; w < config.warmup; ++w) {
            uint64_t wsSize = 0;
            aclOpExecutor* executor = nullptr;

            if (useCustom) {
                customGetWs(tensorInput, tensorOutput, &wsSize, &executor);
            } else {
                aclnnSiluGetWorkspaceSize(tensorInput, tensorOutput, &wsSize, &executor);
            }

            void* workspace = nullptr;
            if (wsSize > 0) aclrtMalloc(&workspace, wsSize, ACL_MEM_MALLOC_HUGE_FIRST);

            if (useCustom) {
                customExec(workspace, wsSize, executor, stream);
            } else {
                aclnnSilu(workspace, wsSize, executor, stream);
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
                customGetWs(tensorInput, tensorOutput, &wsSize, &executor);
            } else {
                aclnnSiluGetWorkspaceSize(tensorInput, tensorOutput, &wsSize, &executor);
            }

            void* workspace = nullptr;
            if (wsSize > 0) aclrtMalloc(&workspace, wsSize, ACL_MEM_MALLOC_HUGE_FIRST);

            timer.Start();
            if (useCustom) {
                customExec(workspace, wsSize, executor, stream);
            } else {
                aclnnSilu(workspace, wsSize, executor, stream);
            }
            timer.Stop();

            float ms = timer.ElapsedMs();
            if (i == 0) firstCallMs = ms;
            else latencies.push_back(ms);

            if (workspace) aclrtFree(workspace);
        }

        bool kernelVerified = VerifyKernelExecutedFloat16(devOutput, dataBytes, totalElems, stream);

        double sum = 0.0, min_lat = latencies.empty() ? 0.0 : latencies[0],
               max_lat = latencies.empty() ? 0.0 : latencies[0];
        for (auto ms : latencies) {
            sum += ms;
            if (ms < min_lat) min_lat = ms;
            if (ms > max_lat) max_lat = ms;
        }
        double avg_ms = latencies.empty() ? 0.0 : sum / latencies.size();

        double total_ops = totalElems * FLOPS_PER_ELEM;
        double gflops = (avg_ms > 0) ? (total_ops / 1e9) / (avg_ms / 1e3) : 0.0;

        AccuracyResult acc{};
        PrintPerfJsonEx("silu", "", shapeArgs[0], totalElems, avg_ms, min_lat, max_lat,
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
        AccuracyResult acc = VerifyAccuracyFp16(devOutputCustom, devOutputOfficial, totalElems, stream);
        std::cerr << "[ACCURACY] silu L2_ratio=" << std::fixed << std::setprecision(6)
                  << acc.l2_ratio << " max_diff=" << acc.max_diff
                  << " verified=" << (acc.verified ? "true" : "false") << std::endl;
    }

    if (tensorInput) aclDestroyTensor(tensorInput);
    if (tensorOutputCustom) aclDestroyTensor(tensorOutputCustom);
    if (tensorOutputOfficial) aclDestroyTensor(tensorOutputOfficial);
    if (devInput) aclrtFree(devInput);
    if (devOutputCustom) aclrtFree(devOutputCustom);
    if (devOutputOfficial) aclrtFree(devOutputOfficial);
    aclrtDestroyStream(stream);
    UnloadCustomOpLib(customLib);
    AclFinalize(0);

    return 0;
}
