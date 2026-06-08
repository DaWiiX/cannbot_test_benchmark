/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 *
 * perf_layer_norm.cpp
 * LayerNorm 算子性能测试程序 - 支持自定义 API 和官方 API 直调对比
 *
 * 用法: perf_layer_norm <input_shape> <normalized_shape> [-t custom|official|both] [-i N] [-w N] [-l /path/to/libcust_opapi.so]
 * 示例: perf_layer_norm "1024,1024" "1024" -t both -l /path/to/layer_norm/libcust_opapi.so
 *
 * 自定义 API 通过 dlopen 动态加载，避免与官方 aclnnLayerNorm 符号冲突
 */

#include <iostream>
#include <vector>
#include <string>
#include <cmath>
#include <algorithm>

#include "acl/acl.h"
#include "aclnnop/aclnn_layer_norm.h"
#include "perf_common.h"

// 自定义 API 函数指针类型
using LayerNormGetWsFn = aclnnStatus(*)(const aclTensor*, const aclIntArray*, const aclTensor*,
                                         const aclTensor*, double, aclTensor*, aclTensor*, aclTensor*,
                                         uint64_t*, aclOpExecutor**);
using LayerNormExecFn  = aclnnStatus(*)(void*, uint64_t, aclOpExecutor*, aclrtStream);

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

    if (shapeArgs.size() < 2) {
        std::cerr << "Usage: " << argv[0]
                  << " <input_shape> <normalized_shape> [-t custom|official|both] [-i N] [-w N] [-l libpath]"
                  << std::endl;
        return 1;
    }

    auto shape = ParseShape(shapeArgs[0]);
    auto normalizedShape = ParseShape(shapeArgs[1]);
    int64_t totalElems = ShapeSize(shape);

    if (totalElems == 0) {
        AccuracyResult emptyAcc{};
        PrintPerfJsonEx("layer_norm", "", shapeArgs[0], 0, 0, 0, 0, 0, 0, false, emptyAcc,
                        config.iterations, config.warmup, "custom");
        return 0;
    }

    // 加载自定义算子库
    void* customLib = nullptr;
    LayerNormGetWsFn customGetWs = nullptr;
    LayerNormExecFn  customExec  = nullptr;

    std::string libPath = GetCustomLibPath(argc, argv);
    if ((config.type == "custom" || config.type == "both") && !libPath.empty()) {
        customLib = LoadCustomOpLib(libPath);
        if (customLib) {
            customGetWs = GetCustomSymbol<LayerNormGetWsFn>(customLib, "aclnnLayerNormGetWorkspaceSize");
            customExec  = GetCustomSymbol<LayerNormExecFn>(customLib, "aclnnLayerNorm");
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
    int64_t normalizedElems = ShapeSize(normalizedShape);

    std::vector<uint16_t> hostInput(totalElems);
    std::vector<uint16_t> hostGamma(normalizedElems);
    std::vector<uint16_t> hostBeta(normalizedElems);
    GenerateRandomHalfData(hostInput.data(), totalElems);
    GenerateRandomHalfData(hostGamma.data(), normalizedElems, 43);
    GenerateRandomHalfData(hostBeta.data(), normalizedElems, 44);

    // 分配 NPU 内存
    void* devInput = nullptr;
    void* devOutputCustom = nullptr;
    void* devOutputOfficial = nullptr;
    void* devGamma = nullptr;
    void* devBeta = nullptr;
    void* devMean = nullptr;
    void* devRstd = nullptr;

    aclrtMalloc(&devInput, dataBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&devOutputCustom, dataBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&devOutputOfficial, dataBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&devGamma, normalizedElems * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&devBeta, normalizedElems * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST);

    int64_t meanElems = totalElems / normalizedElems;
    aclrtMalloc(&devMean, meanElems * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&devRstd, meanElems * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST);

    aclrtMemcpy(devInput, dataBytes, hostInput.data(), dataBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(devGamma, normalizedElems * sizeof(uint16_t), hostGamma.data(),
                normalizedElems * sizeof(uint16_t), ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(devBeta, normalizedElems * sizeof(uint16_t), hostBeta.data(),
                normalizedElems * sizeof(uint16_t), ACL_MEMCPY_HOST_TO_DEVICE);

    // 创建 aclTensor
    auto inputStrides = ComputeStrides(shape);
    auto normStrides = ComputeStrides(normalizedShape);
    std::vector<int64_t> meanShape = {meanElems};
    auto meanStrides = ComputeStrides(meanShape);

    aclTensor* tensorInput = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT16,
                                             inputStrides.data(), 0, ACL_FORMAT_ND,
                                             shape.data(), shape.size(), devInput);
    aclTensor* tensorGamma = aclCreateTensor(normalizedShape.data(), normalizedShape.size(), ACL_FLOAT16,
                                              normStrides.data(), 0, ACL_FORMAT_ND,
                                              normalizedShape.data(), normalizedShape.size(), devGamma);
    aclTensor* tensorBeta = aclCreateTensor(normalizedShape.data(), normalizedShape.size(), ACL_FLOAT16,
                                             normStrides.data(), 0, ACL_FORMAT_ND,
                                             normalizedShape.data(), normalizedShape.size(), devBeta);
    aclTensor* tensorOutputCustom = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT16,
                                                     inputStrides.data(), 0, ACL_FORMAT_ND,
                                                     shape.data(), shape.size(), devOutputCustom);
    aclTensor* tensorOutputOfficial = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT16,
                                                       inputStrides.data(), 0, ACL_FORMAT_ND,
                                                       shape.data(), shape.size(), devOutputOfficial);
    aclTensor* tensorMean = aclCreateTensor(meanShape.data(), meanShape.size(), ACL_FLOAT16,
                                            meanStrides.data(), 0, ACL_FORMAT_ND,
                                            meanShape.data(), meanShape.size(), devMean);
    aclTensor* tensorRstd = aclCreateTensor(meanShape.data(), meanShape.size(), ACL_FLOAT16,
                                            meanStrides.data(), 0, ACL_FORMAT_ND,
                                            meanShape.data(), meanShape.size(), devRstd);

    aclIntArray* normShapeArray = aclCreateIntArray(normalizedShape.data(), normalizedShape.size());
    double epsilon = 1e-5;

    constexpr double FLOPS_PER_ELEM = 15.0;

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
                customGetWs(tensorInput, normShapeArray, tensorGamma, tensorBeta,
                            epsilon, tensorOutput, tensorMean, tensorRstd,
                            &wsSize, &executor);
            } else {
                aclnnLayerNormGetWorkspaceSize(tensorInput, normShapeArray, tensorGamma, tensorBeta,
                                               epsilon, tensorOutput, tensorMean, tensorRstd,
                                               &wsSize, &executor);
            }

            void* workspace = nullptr;
            if (wsSize > 0) aclrtMalloc(&workspace, wsSize, ACL_MEM_MALLOC_HUGE_FIRST);

            if (useCustom) {
                customExec(workspace, wsSize, executor, stream);
            } else {
                aclnnLayerNorm(workspace, wsSize, executor, stream);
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
                customGetWs(tensorInput, normShapeArray, tensorGamma, tensorBeta,
                            epsilon, tensorOutput, tensorMean, tensorRstd,
                            &wsSize, &executor);
            } else {
                aclnnLayerNormGetWorkspaceSize(tensorInput, normShapeArray, tensorGamma, tensorBeta,
                                               epsilon, tensorOutput, tensorMean, tensorRstd,
                                               &wsSize, &executor);
            }

            void* workspace = nullptr;
            if (wsSize > 0) aclrtMalloc(&workspace, wsSize, ACL_MEM_MALLOC_HUGE_FIRST);

            timer.Start();
            if (useCustom) {
                customExec(workspace, wsSize, executor, stream);
            } else {
                aclnnLayerNorm(workspace, wsSize, executor, stream);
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
        PrintPerfJsonEx("layer_norm", "", shapeArgs[0], totalElems, avg_ms, min_lat, max_lat,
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
        std::cerr << "[ACCURACY] layer_norm L2_ratio=" << std::fixed << std::setprecision(6)
                  << acc.l2_ratio << " max_diff=" << acc.max_diff
                  << " verified=" << (acc.verified ? "true" : "false") << std::endl;
    }

    if (normShapeArray) aclDestroyIntArray(normShapeArray);
    if (tensorInput) aclDestroyTensor(tensorInput);
    if (tensorOutputCustom) aclDestroyTensor(tensorOutputCustom);
    if (tensorOutputOfficial) aclDestroyTensor(tensorOutputOfficial);
    if (tensorGamma) aclDestroyTensor(tensorGamma);
    if (tensorBeta) aclDestroyTensor(tensorBeta);
    if (tensorMean) aclDestroyTensor(tensorMean);
    if (tensorRstd) aclDestroyTensor(tensorRstd);
    if (devInput) aclrtFree(devInput);
    if (devOutputCustom) aclrtFree(devOutputCustom);
    if (devOutputOfficial) aclrtFree(devOutputOfficial);
    if (devGamma) aclrtFree(devGamma);
    if (devBeta) aclrtFree(devBeta);
    if (devMean) aclrtFree(devMean);
    if (devRstd) aclrtFree(devRstd);
    aclrtDestroyStream(stream);
    UnloadCustomOpLib(customLib);
    AclFinalize(0);

    return 0;
}
