/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 *
 * perf_batch_norm.cpp
 * BatchNorm 算子性能测试程序 - 支持自定义 API 和官方 API 直调对比
 *
 * 用法: perf_batch_norm <N> <C> <H> <W> [-t custom|official|both] [-i N] [-w N] [-l /path/to/libcust_opapi.so]
 * 示例: perf_batch_norm 4 64 112 112 -t both -l /path/to/batch_norm/libcust_opapi.so
 *
 * 注意：自定义 API 与官方 API 签名不同！
 *   自定义：aclnnBatchNormGetWorkspaceSize(x, gamma, beta, eps, y, saveMean, saveInvStd, ...)
 *   官方：  aclnnBatchNormGetWorkspaceSize(input, weight, bias, runningMean, runningVar,
 *                                       training, momentum, eps, output, saveMean, saveInvstd, ...)
 * 自定义 API 通过 dlopen 动态加载，避免与官方 aclnnBatchNorm 符号冲突
 */

#include <iostream>
#include <vector>
#include <string>
#include <cmath>
#include <algorithm>

#include "acl/acl.h"
#include "aclnnop/aclnn_batch_norm.h"
#include "perf_common.h"

// 自定义 API 函数指针类型（与官方签名不同：无 runningMean/runningVar/training/momentum）
using BatchNormCustomGetWsFn = aclnnStatus(*)(const aclTensor*, const aclTensor*, const aclTensor*,
                                               double, const aclTensor*, const aclTensor*,
                                               const aclTensor*, uint64_t*, aclOpExecutor**);
using BatchNormCustomExecFn  = aclnnStatus(*)(void*, uint64_t, aclOpExecutor*, aclrtStream);

int main(int argc, char* argv[]) {
    // 先提取 N,C,H,W 位置参数（它们在 -t/-i/-w/-l 之前）
    // 然后重构 argv 供 ParseBenchmarkArgs 解析
    if (argc < 5) {
        std::cerr << "Usage: " << argv[0]
                  << " <N> <C> <H> <W> [-t custom|official|both] [-i N] [-w N] [-l libpath]"
                  << std::endl;
        return 1;
    }

    int64_t N = std::stoll(argv[1]);
    int64_t C = std::stoll(argv[2]);
    int64_t H = std::stoll(argv[3]);
    int64_t W = std::stoll(argv[4]);

    // 重构 argv 以便 ParseBenchmarkArgs 解析位置参数之后的选项
    std::vector<char*> args;
    args.push_back(argv[0]);
    for (int i = 5; i < argc; ++i) {
        args.push_back(argv[i]);
    }
    int newArgc = static_cast<int>(args.size());

    BenchmarkConfig config = ParseBenchmarkArgs(newArgc, args.data());

    std::vector<int64_t> inputShape = {N, C, H, W};
    std::vector<int64_t> channelShape = {C};  // gamma/beta/mean/invstd shape

    int64_t totalElems = N * C * H * W;
    int64_t channelElems = C;

    std::string shapeStr = std::to_string(N) + "," + std::to_string(C) + ","
                           + std::to_string(H) + "," + std::to_string(W);

    if (totalElems == 0) {
        AccuracyResult emptyAcc{};
        PrintPerfJsonEx("batch_norm", "", shapeStr, 0, 0, 0, 0, 0, 0, false, emptyAcc,
                        config.iterations, config.warmup, "custom");
        return 0;
    }

    // 加载自定义算子库
    void* customLib = nullptr;
    BatchNormCustomGetWsFn customGetWs = nullptr;
    BatchNormCustomExecFn  customExec  = nullptr;

    std::string libPath = GetCustomLibPath(newArgc, args.data());
    if ((config.type == "custom" || config.type == "both") && !libPath.empty()) {
        customLib = LoadCustomOpLib(libPath);
        if (customLib) {
            customGetWs = GetCustomSymbol<BatchNormCustomGetWsFn>(customLib, "aclnnBatchNormGetWorkspaceSize");
            customExec  = GetCustomSymbol<BatchNormCustomExecFn>(customLib, "aclnnBatchNorm");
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
    size_t inputBytes = totalElems * sizeof(uint16_t);
    size_t channelBytes = channelElems * sizeof(uint16_t);

    std::vector<uint16_t> hostInput(totalElems);
    std::vector<uint16_t> hostGamma(channelElems);
    std::vector<uint16_t> hostBeta(channelElems);
    GenerateRandomHalfData(hostInput.data(), totalElems, 42, 2.0f);
    GenerateRandomHalfData(hostGamma.data(), channelElems, 43, 1.0f);
    GenerateRandomHalfData(hostBeta.data(), channelElems, 44, 0.0f);

    // 分配 NPU 内存
    void* devInput = nullptr;
    void* devOutputCustom = nullptr;
    void* devOutputOfficial = nullptr;
    void* devGamma = nullptr;
    void* devBeta = nullptr;
    void* devSaveMean = nullptr;
    void* devSaveInvstd = nullptr;
    void* devRunningMean = nullptr;   // 官方 API 需要
    void* devRunningVar = nullptr;    // 官方 API 需要

    aclrtMalloc(&devInput, inputBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&devOutputCustom, inputBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&devOutputOfficial, inputBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&devGamma, channelBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&devBeta, channelBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&devSaveMean, channelBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&devSaveInvstd, channelBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&devRunningMean, channelBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&devRunningVar, channelBytes, ACL_MEM_MALLOC_HUGE_FIRST);

    aclrtMemcpy(devInput, inputBytes, hostInput.data(), inputBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(devGamma, channelBytes, hostGamma.data(), channelBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(devBeta, channelBytes, hostBeta.data(), channelBytes, ACL_MEMCPY_HOST_TO_DEVICE);

    // 创建 aclTensor
    auto inputStrides = ComputeStrides(inputShape);
    auto channelStrides = ComputeStrides(channelShape);

    aclTensor* tensorInput = aclCreateTensor(inputShape.data(), inputShape.size(), ACL_FLOAT16,
                                              inputStrides.data(), 0, ACL_FORMAT_ND,
                                              inputShape.data(), inputShape.size(), devInput);
    aclTensor* tensorGamma = aclCreateTensor(channelShape.data(), channelShape.size(), ACL_FLOAT16,
                                              channelStrides.data(), 0, ACL_FORMAT_ND,
                                              channelShape.data(), channelShape.size(), devGamma);
    aclTensor* tensorBeta = aclCreateTensor(channelShape.data(), channelShape.size(), ACL_FLOAT16,
                                             channelStrides.data(), 0, ACL_FORMAT_ND,
                                             channelShape.data(), channelShape.size(), devBeta);
    aclTensor* tensorOutputCustom = aclCreateTensor(inputShape.data(), inputShape.size(), ACL_FLOAT16,
                                                     inputStrides.data(), 0, ACL_FORMAT_ND,
                                                     inputShape.data(), inputShape.size(), devOutputCustom);
    aclTensor* tensorOutputOfficial = aclCreateTensor(inputShape.data(), inputShape.size(), ACL_FLOAT16,
                                                       inputStrides.data(), 0, ACL_FORMAT_ND,
                                                       inputShape.data(), inputShape.size(), devOutputOfficial);
    aclTensor* tensorSaveMean = aclCreateTensor(channelShape.data(), channelShape.size(), ACL_FLOAT16,
                                                channelStrides.data(), 0, ACL_FORMAT_ND,
                                                channelShape.data(), channelShape.size(), devSaveMean);
    aclTensor* tensorSaveInvstd = aclCreateTensor(channelShape.data(), channelShape.size(), ACL_FLOAT16,
                                                   channelStrides.data(), 0, ACL_FORMAT_ND,
                                                   channelShape.data(), channelShape.size(), devSaveInvstd);
    aclTensor* tensorRunningMean = aclCreateTensor(channelShape.data(), channelShape.size(), ACL_FLOAT16,
                                                    channelStrides.data(), 0, ACL_FORMAT_ND,
                                                    channelShape.data(), channelShape.size(), devRunningMean);
    aclTensor* tensorRunningVar = aclCreateTensor(channelShape.data(), channelShape.size(), ACL_FLOAT16,
                                                   channelStrides.data(), 0, ACL_FORMAT_ND,
                                                   channelShape.data(), channelShape.size(), devRunningVar);

    double epsilon = 1e-5;

    constexpr double FLOPS_PER_ELEM = 12.0;

    auto runTest = [&](bool useCustom) -> void {
        std::string opType = useCustom ? "custom" : "official";
        void* devOutput = useCustom ? devOutputCustom : devOutputOfficial;
        aclTensor* tensorOutput = useCustom ? tensorOutputCustom : tensorOutputOfficial;

        FillOutputMarkerFloat16(devOutput, inputBytes, stream);

        // 预热
        for (int w = 0; w < config.warmup; ++w) {
            uint64_t wsSize = 0;
            aclOpExecutor* executor = nullptr;

            if (useCustom) {
                // 自定义 API 签名：(x, gamma, beta, eps, y, saveMean, saveInvStd, &wsSize, &executor)
                customGetWs(tensorInput, tensorGamma, tensorBeta,
                            epsilon, tensorOutput, tensorSaveMean,
                            tensorSaveInvstd, &wsSize, &executor);
            } else {
                // 官方 API 签名：(input, weight, bias, runningMean, runningVar,
                //                 training, momentum, eps, output, saveMean, saveInvstd, &wsSize, &executor)
                aclnnBatchNormGetWorkspaceSize(tensorInput, tensorGamma, tensorBeta,
                                               tensorRunningMean, tensorRunningVar,
                                               false, 0.1, epsilon,
                                               tensorOutput, tensorSaveMean, tensorSaveInvstd,
                                               &wsSize, &executor);
            }

            void* workspace = nullptr;
            if (wsSize > 0) aclrtMalloc(&workspace, wsSize, ACL_MEM_MALLOC_HUGE_FIRST);

            if (useCustom) {
                customExec(workspace, wsSize, executor, stream);
            } else {
                aclnnBatchNorm(workspace, wsSize, executor, stream);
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
                customGetWs(tensorInput, tensorGamma, tensorBeta,
                            epsilon, tensorOutput, tensorSaveMean,
                            tensorSaveInvstd, &wsSize, &executor);
            } else {
                aclnnBatchNormGetWorkspaceSize(tensorInput, tensorGamma, tensorBeta,
                                               tensorRunningMean, tensorRunningVar,
                                               false, 0.1, epsilon,
                                               tensorOutput, tensorSaveMean, tensorSaveInvstd,
                                               &wsSize, &executor);
            }

            void* workspace = nullptr;
            if (wsSize > 0) aclrtMalloc(&workspace, wsSize, ACL_MEM_MALLOC_HUGE_FIRST);

            timer.Start();
            if (useCustom) {
                customExec(workspace, wsSize, executor, stream);
            } else {
                aclnnBatchNorm(workspace, wsSize, executor, stream);
            }
            timer.Stop();

            float ms = timer.ElapsedMs();
            if (i == 0) firstCallMs = ms;
            else latencies.push_back(ms);

            if (workspace) aclrtFree(workspace);
        }

        bool kernelVerified = VerifyKernelExecutedFloat16(devOutput, inputBytes, totalElems, stream);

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
        PrintPerfJsonEx("batch_norm", "", shapeStr, totalElems, avg_ms, min_lat, max_lat,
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
        std::cerr << "[ACCURACY] batch_norm L2_ratio=" << std::fixed << std::setprecision(6)
                  << acc.l2_ratio << " max_diff=" << acc.max_diff
                  << " verified=" << (acc.verified ? "true" : "false") << std::endl;
    }

    // 清理
    if (tensorInput) aclDestroyTensor(tensorInput);
    if (tensorOutputCustom) aclDestroyTensor(tensorOutputCustom);
    if (tensorOutputOfficial) aclDestroyTensor(tensorOutputOfficial);
    if (tensorGamma) aclDestroyTensor(tensorGamma);
    if (tensorBeta) aclDestroyTensor(tensorBeta);
    if (tensorSaveMean) aclDestroyTensor(tensorSaveMean);
    if (tensorSaveInvstd) aclDestroyTensor(tensorSaveInvstd);
    if (tensorRunningMean) aclDestroyTensor(tensorRunningMean);
    if (tensorRunningVar) aclDestroyTensor(tensorRunningVar);
    if (devInput) aclrtFree(devInput);
    if (devOutputCustom) aclrtFree(devOutputCustom);
    if (devOutputOfficial) aclrtFree(devOutputOfficial);
    if (devGamma) aclrtFree(devGamma);
    if (devBeta) aclrtFree(devBeta);
    if (devSaveMean) aclrtFree(devSaveMean);
    if (devSaveInvstd) aclrtFree(devSaveInvstd);
    if (devRunningMean) aclrtFree(devRunningMean);
    if (devRunningVar) aclrtFree(devRunningVar);
    aclrtDestroyStream(stream);
    UnloadCustomOpLib(customLib);
    AclFinalize(0);

    return 0;
}
