/**
 * verify_accuracy.cpp
 *
 * 确定性验证与精度验证工具
 *
 * 用法:
 *   # 保存模式：运行算子并保存输出到文件
 *   verify_accuracy <op> <shape> <output.bin> save
 *
 *   # 对比模式：对比两个输出文件
 *   verify_accuracy compare <file1.bin> <file2.bin>
 *
 * 流程：
 *   1. 无 vendor 时: verify_accuracy gelu "67108864" /tmp/gelu_official.bin save
 *   2. 安装 vendor:  bash create_vendors.sh install gelu
 *   3. 有 vendor 时: verify_accuracy gelu "67108864" /tmp/gelu_custom.bin save
 *   4. 卸载 vendor:  bash create_vendors.sh uninstall gelu
 *   5. 对比:         verify_accuracy compare /tmp/gelu_official.bin /tmp/gelu_custom.bin
 *
 *   输出不同 → 确认自定义 kernel 被调用
 *   输出相同 → kernel 未被替换（或自定义 kernel 与官方完全一致）
 */

#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <algorithm>

#include "acl/acl.h"
#include "aclnnop/aclnn_gelu.h"
#include "aclnnop/aclnn_silu.h"
#include "aclnnop/aclnn_matmul.h"

// ========== 辅助函数 ==========

static bool aclInitOk = false;

static bool ensureAclInit() {
    if (aclInitOk) return true;
    if (aclInit(nullptr) != ACL_SUCCESS) {
        std::cerr << "aclInit failed\n";
        return false;
    }
    if (aclrtSetDevice(0) != ACL_SUCCESS) {
        std::cerr << "aclrtSetDevice failed\n";
        return false;
    }
    aclInitOk = true;
    return true;
}

static std::vector<int64_t> parseShape(const std::string& s) {
    std::vector<int64_t> shape;
    size_t start = 0;
    while (start < s.size()) {
        size_t end = s.find(',', start);
        if (end == std::string::npos) end = s.size();
        shape.push_back(std::stoll(s.substr(start, end - start)));
        start = end + 1;
    }
    return shape;
}

static std::vector<int64_t> computeStrides(const std::vector<int64_t>& shape) {
    std::vector<int64_t> strides(shape.size(), 1);
    for (int i = (int)shape.size() - 2; i >= 0; --i)
        strides[i] = strides[i + 1] * shape[i + 1];
    return strides;
}

static int64_t shapeSize(const std::vector<int64_t>& shape) {
    int64_t n = 1;
    for (auto d : shape) n *= d;
    return n;
}

static bool saveToFile(const std::string& path, const void* devPtr, size_t bytes, aclrtStream stream) {
    std::vector<uint8_t> host(bytes);
    aclrtMemcpy(host.data(), bytes, devPtr, bytes, ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtSynchronizeStream(stream);
    std::ofstream f(path, std::ios::binary);
    if (!f) { std::cerr << "Cannot open " << path << "\n"; return false; }
    f.write(reinterpret_cast<const char*>(host.data()), bytes);
    return true;
}

// ========== 对比模式 ==========

static int doCompare(const std::string& path1, const std::string& path2) {
    std::ifstream f1(path1, std::ios::binary | std::ios::ate);
    std::ifstream f2(path2, std::ios::binary | std::ios::ate);
    if (!f1 || !f2) { std::cerr << "Cannot open files\n"; return 1; }

    size_t sz1 = f1.tellg(), sz2 = f2.tellg();
    if (sz1 != sz2) {
        std::cout << "SIZE_DIFFERS size1=" << sz1 << " size2=" << sz2 << "\n";
        return 0;
    }

    f1.seekg(0); f2.seekg(0);
    size_t n = sz1 / 2;
    std::vector<uint16_t> h1(n), h2(n);
    f1.read(reinterpret_cast<char*>(h1.data()), sz1);
    f2.read(reinterpret_cast<char*>(h2.data()), sz2);

    // FP16 → float
    auto toFloat = [](uint16_t h) -> float {
        uint32_t f = ((h & 0x8000) << 16) | (((h & 0x7c00) + 0x1C000) << 13) | ((h & 0x03FF) << 13);
        float v; std::memcpy(&v, &f, 4); return v;
    };

    double sumSq = 0, maxDiff = 0;
    size_t diffCount = 0;
    struct Diff { size_t idx; float v1, v2; };
    std::vector<Diff> topDiffs;

    for (size_t i = 0; i < n; ++i) {
        float a = toFloat(h1[i]), b = toFloat(h2[i]);
        float d = std::fabs(a - b);
        if (d > 0) {
            ++diffCount;
            sumSq += d * d;
            if (d > maxDiff) maxDiff = d;
            topDiffs.push_back({i, a, b});
        }
    }

    // L2 相对误差
    double sumRef = 0;
    for (size_t i = 0; i < n; ++i) { float v = toFloat(h2[i]); sumRef += v * v; }
    double l2Ratio = (sumRef > 0) ? std::sqrt(sumSq / sumRef) : 0;

    // 排序取 top10
    std::sort(topDiffs.begin(), topDiffs.end(),
        [](const Diff& a, const Diff& b) { return std::fabs(a.v1 - a.v2) > std::fabs(b.v1 - b.v2); });

    std::cout << "COMPARE_RESULT\n";
    std::cout << "  total_elements=" << n << "\n";
    std::cout << "  diff_elements=" << diffCount << "\n";
    std::cout << "  l2_relative_error=" << std::scientific << std::setprecision(6) << l2Ratio << "\n";
    std::cout << "  max_abs_diff=" << std::scientific << std::setprecision(6) << maxDiff << "\n";

    bool differ = (diffCount > 0);
    std::cout << "  outputs_differ=" << (differ ? "YES" : "NO") << "\n";
    if (differ) {
        std::cout << "  → 确认：两次执行使用了不同的 kernel（自定义 kernel 已被调用）\n";
    } else {
        std::cout << "  → 警告：两次输出完全相同，可能自定义 kernel 未被调用\n";
    }

    // 精度判定（FP16 下 L2 < 1e-3 视为正常）
    bool precisionOk = (l2Ratio < 1e-3);
    std::cout << "  precision_ok=" << (precisionOk ? "YES" : "NO") << "\n";
    if (precisionOk && differ) {
        std::cout << "  → 自定义 kernel 精度正常（L2 < 1e-3）\n";
    } else if (!precisionOk && differ) {
        std::cout << "  → 自定义 kernel 精度可能有问题（L2 >= 1e-3）\n";
    }

    size_t show = std::min(topDiffs.size(), (size_t)10);
    if (show > 0) {
        std::cout << "  top_diffs:\n";
        for (size_t i = 0; i < show; ++i) {
            auto& d = topDiffs[i];
            std::cout << "    [" << d.idx << "] " << std::scientific << std::setprecision(6)
                      << d.v1 << " vs " << d.v2 << "  diff=" << std::fabs(d.v1 - d.v2) << "\n";
        }
    }

    return 0;
}

// ========== 算子运行 ==========

static aclTensor* makeTensor(void* devPtr, const std::vector<int64_t>& shape) {
    auto strides = computeStrides(shape);
    return aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT16,
                           strides.data(), 0, ACL_FORMAT_ND,
                           shape.data(), shape.size(), devPtr);
}

static bool runGelu(const std::vector<int64_t>& shape, const std::string& outPath, aclrtStream stream) {
    int64_t n = shapeSize(shape);
    size_t bytes = n * sizeof(uint16_t);

    void* devIn = nullptr; void* devOut = nullptr;
    aclrtMalloc(&devIn, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&devOut, bytes, ACL_MEM_MALLOC_HUGE_FIRST);

    // 生成确定性输入数据
    std::vector<uint16_t> hostIn(n);
    for (int64_t i = 0; i < n; ++i) hostIn[i] = (uint16_t)(i % 2000 + 1);
    aclrtMemcpy(devIn, bytes, hostIn.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);

    aclTensor* tIn = makeTensor(devIn, shape);
    aclTensor* tOut = makeTensor(devOut, shape);

    uint64_t wsSize = 0; aclOpExecutor* executor = nullptr;
    aclnnStatus ret = aclnnGeluGetWorkspaceSize(tIn, tOut, &wsSize, &executor);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclnnGeluGetWorkspaceSize failed: " << ret << "\n";
        aclDestroyTensor(tIn); aclDestroyTensor(tOut);
        aclrtFree(devIn); aclrtFree(devOut);
        return false;
    }

    void* ws = nullptr;
    if (wsSize > 0) aclrtMalloc(&ws, wsSize, ACL_MEM_MALLOC_HUGE_FIRST);
    ret = aclnnGelu(ws, wsSize, executor, stream);
    aclrtSynchronizeStream(stream);

    bool ok = saveToFile(outPath, devOut, bytes, stream);
    std::cout << "SAVE gelu " << outPath << " ret=" << ret << " ok=" << ok << "\n";

    if (ws) aclrtFree(ws);
    aclDestroyTensor(tIn); aclDestroyTensor(tOut);
    aclrtFree(devIn); aclrtFree(devOut);
    return ok;
}

static bool runSilu(const std::vector<int64_t>& shape, const std::string& outPath, aclrtStream stream) {
    int64_t n = shapeSize(shape);
    size_t bytes = n * sizeof(uint16_t);

    void* devIn = nullptr; void* devOut = nullptr;
    aclrtMalloc(&devIn, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&devOut, bytes, ACL_MEM_MALLOC_HUGE_FIRST);

    std::vector<uint16_t> hostIn(n);
    for (int64_t i = 0; i < n; ++i) hostIn[i] = (uint16_t)(i % 2000 + 1);
    aclrtMemcpy(devIn, bytes, hostIn.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);

    aclTensor* tIn = makeTensor(devIn, shape);
    aclTensor* tOut = makeTensor(devOut, shape);

    uint64_t wsSize = 0; aclOpExecutor* executor = nullptr;
    aclnnStatus ret = aclnnSiluGetWorkspaceSize(tIn, tOut, &wsSize, &executor);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclnnSiluGetWorkspaceSize failed: " << ret << "\n";
        aclDestroyTensor(tIn); aclDestroyTensor(tOut);
        aclrtFree(devIn); aclrtFree(devOut);
        return false;
    }

    void* ws = nullptr;
    if (wsSize > 0) aclrtMalloc(&ws, wsSize, ACL_MEM_MALLOC_HUGE_FIRST);
    ret = aclnnSilu(ws, wsSize, executor, stream);
    aclrtSynchronizeStream(stream);

    bool ok = saveToFile(outPath, devOut, bytes, stream);
    std::cout << "SAVE silu " << outPath << " ret=" << ret << " ok=" << ok << "\n";

    if (ws) aclrtFree(ws);
    aclDestroyTensor(tIn); aclDestroyTensor(tOut);
    aclrtFree(devIn); aclrtFree(devOut);
    return ok;
}

static bool runMatmul(const std::vector<int64_t>& shape, const std::string& outPath, aclrtStream stream) {
    // shape: M,N,K → A(M,K) @ B(K,N) = C(M,N)
    if (shape.size() != 3) {
        std::cerr << "matmul shape must be M,N,K\n";
        return false;
    }
    int64_t M = shape[0], N = shape[1], K = shape[2];
    std::vector<int64_t> shapeA = {M, K}, shapeB = {K, N}, shapeC = {M, N};
    size_t bytesA = M * K * sizeof(uint16_t);
    size_t bytesB = K * N * sizeof(uint16_t);
    size_t bytesC = M * N * sizeof(uint16_t);

    void* devA = nullptr; void* devB = nullptr; void* devC = nullptr;
    aclrtMalloc(&devA, bytesA, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&devB, bytesB, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&devC, bytesC, ACL_MEM_MALLOC_HUGE_FIRST);

    // 确定性输入
    std::vector<uint16_t> hostA(M * K), hostB(K * N);
    for (int64_t i = 0; i < M * K; ++i) hostA[i] = (uint16_t)(i % 2000 + 1);
    for (int64_t i = 0; i < K * N; ++i) hostB[i] = (uint16_t)(i % 1500 + 1);
    aclrtMemcpy(devA, bytesA, hostA.data(), bytesA, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(devB, bytesB, hostB.data(), bytesB, ACL_MEMCPY_HOST_TO_DEVICE);

    aclTensor* tA = makeTensor(devA, shapeA);
    aclTensor* tB = makeTensor(devB, shapeB);
    aclTensor* tC = makeTensor(devC, shapeC);

    int8_t cubeMathType = 1;  // ALLOW_FP32_DOWN_PRECISION
    uint64_t wsSize = 0; aclOpExecutor* executor = nullptr;
    aclnnStatus ret = aclnnMatmulGetWorkspaceSize(tA, tB, tC, cubeMathType, &wsSize, &executor);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclnnMatmulGetWorkspaceSize failed: " << ret << "\n";
        aclDestroyTensor(tA); aclDestroyTensor(tB); aclDestroyTensor(tC);
        aclrtFree(devA); aclrtFree(devB); aclrtFree(devC);
        return false;
    }

    void* ws = nullptr;
    if (wsSize > 0) aclrtMalloc(&ws, wsSize, ACL_MEM_MALLOC_HUGE_FIRST);
    ret = aclnnMatmul(ws, wsSize, executor, stream);
    aclrtSynchronizeStream(stream);

    bool ok = saveToFile(outPath, devC, bytesC, stream);
    std::cout << "SAVE matmul " << outPath << " ret=" << ret << " ok=" << ok << "\n";

    if (ws) aclrtFree(ws);
    aclDestroyTensor(tA); aclDestroyTensor(tB); aclDestroyTensor(tC);
    aclrtFree(devA); aclrtFree(devB); aclrtFree(devC);
    return ok;
}

// ========== main ==========

int main(int argc, char* argv[]) {
    if (argc < 2) {
        std::cerr << "Usage:\n"
                  << "  " << argv[0] << " <op> <shape> <output.bin> save\n"
                  << "  " << argv[0] << " compare <file1.bin> <file2.bin>\n"
                  << "\n"
                  << "Ops: gelu, silu, matmul\n"
                  << "Shape examples: \"67108864\" (gelu/silu), \"1024,1024,1024\" (matmul M,N,K)\n";
        return 1;
    }

    std::string cmd = argv[1];

    // 对比模式
    if (cmd == "compare") {
        if (argc < 4) {
            std::cerr << "Usage: " << argv[0] << " compare <file1.bin> <file2.bin>\n";
            return 1;
        }
        return doCompare(argv[2], argv[3]);
    }

    // 保存模式
    if (argc < 5 || std::string(argv[4]) != "save") {
        std::cerr << "Usage: " << argv[0] << " <op> <shape> <output.bin> save\n";
        return 1;
    }

    std::string op = argv[1];
    std::string shapeStr = argv[2];
    std::string outPath = argv[3];

    if (!ensureAclInit()) return 1;

    aclrtStream stream = nullptr;
    if (aclrtCreateStream(&stream) != ACL_SUCCESS) {
        std::cerr << "aclrtCreateStream failed\n";
        return 1;
    }

    auto shape = parseShape(shapeStr);
    bool ok = false;

    if (op == "gelu") {
        ok = runGelu(shape, outPath, stream);
    } else if (op == "silu") {
        ok = runSilu(shape, outPath, stream);
    } else if (op == "matmul") {
        ok = runMatmul(shape, outPath, stream);
    } else {
        std::cerr << "Unknown op: " << op << " (supported: gelu, silu, matmul)\n";
        return 1;
    }

    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    return ok ? 0 : 1;
}
