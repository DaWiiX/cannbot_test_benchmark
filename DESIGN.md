# 设计文档：CANNBot 算子性能基准测试框架

## 1. 背景与目标

### 1.1 问题

CANNBot 通过不同 LLM（DeepSeek V4 Flash / DeepSeek V4 Pro / GLM 5.1）自动生成了大量算子，但这些算子在交付后存在：
- **测试标准不统一**：不同 shell 脚本使用不同的 vendor 切换机制（config.ini 操控 / 目录重命名 / 直接 API 调用），参数默认值不一致
- **对比基线不可信**：旧测试方法中自定义算子通过 dlopen 加载 host 侧代码但未实际在 NPU 上执行 kernel
- **覆盖不完整**：batchnorm、matmul_softmax 无测试；gelu/silu 无直接对比能力
- **缺乏正确性验证**：仅验证 kernel 是否执行（标记值是否被覆写），不验证计算结果是否正确

### 1.2 目标

构建**统一的、可信的**算子性能基准测试框架：
- 自定义算子与官方算子都在 **NPU 上实际执行 kernel**，获得真实的执行时间
- 针对不同算子类型设计**差异化的测试用例**（不同 shape、数量级、维度）
- 统一测试参数、计时方法、报告格式

### 1.3 覆盖范围

**纳入测试的算子**（6 种，均有编译产物）：

| 算子 | 官方 API | 自定义 API | 涉及项目 |
|------|---------|-----------|---------|
| Gelu | `aclnnGelu` | `aclnnGelu` (vendor) | deepseek_gelu, glm |
| Silu | `aclnnSilu` | `aclnnSilu` (vendor) | deepseek_silu |
| LayerNorm | `aclnnLayerNorm` | `aclnnLayerNorm` (vendor) | glm_layernorm |
| Matmul | `aclnnMatmul` | `aclnnMatmul` (vendor) | deepseek_matmul, glm_matmul |
| BatchNorm | `aclnnBatchNorm` | `aclnnBatchNorm` (vendor) | deepseek_batchnorm |
| MatmulSoftmax | `aclnnMatmulSoftmax` | `aclnnMatmulSoftmax` (vendor) | deepseek_matmul_softmax |

> **注意**：自定义算子和官方算子使用**相同的 API 名称**（如 `aclnnGelu`）。通过 CANN vendor 机制切换实际执行的 kernel。

---

## 2. 架构设计

### 2.1 核心设计：两阶段 Vendor 路由测试

**关键发现**：CANN 的 `liboptiling.so` 在进程启动时扫描 `vendors/` 目录，将自定义算子的 kernel 注册到全局 `OpImplSpaceRegistry`。之后所有 `aclnnXxx` 调用都路由到已注册的 kernel。

```
┌─────────────────────────────────────────────────────────────────┐
│                     run_benchmark.py                            │
│  Phase 1: 安装 vendor → 运行二进制 → 自定义 kernel (NPU 执行)    │
│  Phase 2: 卸载 vendor → 运行二进制 → 官方 kernel (NPU 执行)      │
│  生成对比报告                                                    │
└────────────────────────┬────────────────────────────────────────┘
                         │ subprocess
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│               perf_<op_name> (C++ 二进制)                       │
│  始终使用 -t official（链接的 aclnnXxx API）                     │
│  vendor 安装时：liboptiling.so 路由 → 自定义 kernel → NPU 执行   │
│  vendor 卸载时：liboptiling.so 路由 → 官方 kernel → NPU 执行     │
└────────────────────────┬────────────────────────────────────────┘
                         │
          ┌──────────────┼──────────────┐
          ▼              ▼              ▼
   CANN libopapi.so  liboptiling.so  perf_common.h
   (链接的官方 API)  (kernel 路由)   (公共工具)
                         │
                         ▼
              ┌─────────────────────┐
              │  vendors/ 目录      │
              │  ├── gelu_custom/   │  ← 安装时：自定义 kernel
              │  ├── silu_custom/   │
              │  └── ...            │
              │  config.ini         │  ← load_priority 控制加载
              └─────────────────────┘
```

### 2.2 为什么不用 dlopen 直接调用？

早期方案尝试通过 `dlopen(RTLD_LOCAL)` 加载 `libcust_opapi.so`，用 `dlsym` 获取函数指针来调用自定义 API。但这存在根本问题：

1. **dlopen 只加载 host 侧调度代码**，不加载 kernel 二进制（.o 文件）
2. **kernel 路由由 `liboptiling.so` 全局控制**，无论通过 dlopen 还是链接的 API 调用，底层都走同一个 `OpImplSpaceRegistry`
3. dlopen 方式的自定义算子耗时 ~25μs（固定调度开销），**不是真实 kernel 执行时间**

### 2.3 两阶段测试流程

```
Phase 1 (Custom):
  1. VendorManager.install(["gelu"])
     → 复制 gelu_custom/ 到 ${ASCEND_HOME_PATH}/opp/vendors/
     → 写入 config.ini: load_priority=gelu_custom
  2. 运行 perf_gelu -t official 1024 -i 50 -w 5
     → 进程启动，liboptiling.so 扫描 vendors/
     → 注册 gelu_custom 的 kernel 到 OpImplSpaceRegistry
     → aclnnGelu 调用 → 自定义 kernel 在 NPU 上执行
     → 输出 JSON: op_type="official"（Python 覆盖为 "custom"）

Phase 2 (Official):
  1. VendorManager.uninstall()
     → 删除 vendors/gelu_custom/
     → 删除 config.ini
  2. 运行 perf_gelu -t official 1024 -i 50 -w 5
     → 进程启动，vendors/ 为空
     → 使用内置官方 kernel
     → aclnnGelu 调用 → 官方 kernel 在 NPU 上执行
     → 输出 JSON: op_type="official"
```

### 2.4 Vendor 安装结构

从各项目的 `_CPack_Packages` 中复制完整的 vendor 结构：

```
${ASCEND_HOME_PATH}/opp/vendors/<vendor_name>/
├── op_api/
│   ├── include/aclnn_xxx.h          # 头文件
│   └── lib/libcust_opapi.so         # host 侧 API
├── op_impl/ai_core/tbe/
│   ├── config/ascend910b/           # 算子配置
│   ├── kernel/ascend910b/<op>/      # NPU kernel 二进制 (.o + .json)
│   ├── kernel/config/ascend910b/    # kernel 配置
│   ├── <op>_impl/dynamic/           # tiling 实现
│   └── op_tiling/lib/linux/aarch64/ # libcust_opmaster_rt2.0.so
├── op_proto/
│   ├── inc/op_proto.h
│   └── lib/linux/aarch64/           # libcust_opsproto_rt2.0.so
├── framework/
│   └── tensorflow/npu_supported_ops.json
└── version.info
```

### 2.5 自定义算子库搜索路径

| op_name | vendor_name | 项目路径 |
|---------|-------------|---------|
| gelu | gelu_custom | cannbot_test_claude_deepseek_gelu/operators/gelu |
| silu | silu_custom | cannbot_test_claude_deepseek_silu/operators/silu |
| layer_norm | layer_norm_custom | cannbot_test_claude_glm_layernorm/operators/layer_norm |
| matmul | matmul_custom | cannbot_test_claude_deepseek_matmul/operators/matmul |
| batch_norm | batchnorm_custom | cannbot_test_claude_deepseek/operators/batchnorm |
| matmul_softmax | matmul_softmax_custom | cannbot_test_claude_deepseek/operators/matmul_softmax |

---

## 3. 性能测试二进制设计

### 3.1 统一命令行接口

```
perf_<op_name> <shape_args...> [-t custom|official|both] [-i ITERATIONS] [-w WARMUP] [-l LIB_PATH]
```

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `<shape_args>` | 算子相关的 shape 参数 | 必填 |
| `-t` / `--type` | 测试类型：custom / official / both | both |
| `-i` / `--iterations` | 测量迭代次数 | 100 |
| `-w` / `--warmup` | 预热次数 | 10 |
| `-l` / `--lib` | 自定义算子库路径（仅 -t custom 时需要） | 无 |

**注意**：在两阶段测试模式下，Python 编排脚本始终使用 `-t official`，通过 vendor 安装/卸载控制实际执行的 kernel。`-l` 参数仅在单独测试自定义 API 时使用。

### 3.2 JSON 输出格式

```json
{
  "op_name": "gelu",
  "shape": "67108864",
  "elems": 67108864,
  "avg_ms": 0.2916,
  "min_ms": 0.2850,
  "max_ms": 0.3100,
  "first_call_ms": 0.3500,
  "iters": 50,
  "warmup": 5,
  "gflops": 2301.15,
  "kernel_verified": true,
  "accuracy_verified": false,
  "accuracy_l2_ratio": 0.000000,
  "op_type": "official"
}
```

---

## 4. 测试用例设计

### 4.1 Gelu（逐元素激活函数）

**FLOPs/元素：10**

| # | Shape | 元素数 | 测试角度 |
|---|-------|--------|---------|
| 1 | [1024] | 1K | 极小 shape，调度开销占比大 |
| 2 | [16384] | 16K | 小 shape |
| 3 | [262144] | 256K | 中小 shape |
| 4 | [1048576] | 1M | 中等 shape |
| 5 | [4194304] | 4M | 中大 shape |
| 6 | [16777216] | 16M | 大 shape |
| 7 | [67108864] | 64M | 极大 shape，接近峰值带宽 |

### 4.2 Silu（逐元素激活函数）

**FLOPs/元素：8**

| # | Shape | 元素数 | 测试角度 |
|---|-------|--------|---------|
| 1-7 | 同 Gelu | - | - |

### 4.3 LayerNorm（归约类算子）

**FLOPs/元素：15**

| # | Input Shape | Normalized Shape | 元素数 | 测试角度 |
|---|-------------|-----------------|--------|---------|
| 1 | [1024, 1024] | [1024] | 1M | 小 hidden，标准场景 |
| 2 | [4096, 1024] | [1024] | 4M | 大 batch 小 hidden |
| 3 | [8192, 1024] | [1024] | 8M | 极端大 batch |
| 4 | [1024, 4096] | [4096] | 4M | 大 hidden |
| 5 | [4096, 4096] | [4096] | 16M | 大 batch 大 hidden |
| 6 | [1, 67108864] | [67108864] | 64M | 极端单 batch |
| 7 | [65536, 1024] | [1024] | 64M | 极端大 batch 极大元素 |

### 4.4 Matmul（矩阵乘法）

**FLOPs = 2 × M × N × K**

| # | M | K | N | 测试角度 |
|---|---|---|---|---------|
| 1 | 1024 | 1024 | 1024 | 方阵 小 |
| 2 | 2048 | 1024 | 2048 | 矩形 中 |
| 3 | 4096 | 4096 | 4096 | 方阵 大 |
| 4 | 8192 | 1024 | 8192 | 极端 M=N |
| 5 | 1 | 4096 | 4096 | 向量×矩阵 |
| 6 | 1024 | 1 | 1024 | 矩阵×向量 |
| 7 | 127 | 129 | 256 | NonAligned 非对齐 |

### 4.5 BatchNorm（归约类算子，4D）

**FLOPs/元素：12**

| # | N | C | H | W | 测试角度 |
|---|---|---|---|---|---------|
| 1 | 1 | 64 | 112 | 112 | 经典小 batch |
| 2 | 4 | 64 | 112 | 112 | 小 batch |
| 3 | 32 | 64 | 56 | 56 | 中 batch |
| 4 | 128 | 256 | 14 | 14 | 大 channel 小空间 |
| 5 | 32 | 512 | 7 | 7 | 大 channel 极小空间 |
| 6 | 1 | 2048 | 7 | 7 | 极大 channel |

### 4.6 MatmulSoftmax（融合算子）

**FLOPs = 2×M×N×K + 3×M×N**

| # | M | K | N | 测试角度 |
|---|---|---|---|---------|
| 1 | 1024 | 1024 | 1024 | 小方阵 |
| 2 | 2048 | 1024 | 2048 | 矩形 |
| 3 | 4096 | 4096 | 4096 | 大方阵 |
| 4 | 1 | 4096 | 4096 | Attention Q×K 场景 |

---

## 5. perf_common.h 公共组件

### 5.1 核心组件

| 组件 | 说明 |
|------|------|
| `NpuTimer` | NPU 端 `aclrtEvent` 精确计时 |
| `VerifyKernelExecutedFloat16/32` | Kernel 执行验证（标记值覆写检测） |
| `FillOutputMarkerFloat16/32` | 预填充输出标记值 |
| `BenchmarkConfig` + `ParseBenchmarkArgs` | 统一命令行解析（`-t`/`-i`/`-w`/`-l`） |
| `LoadCustomOpLib` / `GetCustomSymbol` | dlopen/dlsym 工具（用于 `-t custom` 模式） |
| `PrintPerfJson` | JSON 输出 |
| `ParseShape` / `ShapeSize` | Shape 工具 |
| `FloatToHalf` / `HalfToFloat` | FP16 转换 |

### 5.2 dlopen 工具（-t custom 模式专用）

```cpp
// 加载自定义算子库（RTLD_LOCAL 隔离符号）
void* LoadCustomOpLib(const std::string& libPath);

// 获取函数指针
template<typename FuncPtr>
FuncPtr GetCustomSymbol(void* handle, const char* symbolName);

// 卸载
void UnloadCustomOpLib(void* handle);
```

---

## 6. CMake 构建

### 6.1 函数化构建

```cmake
function(add_perf_binary OP_NAME)
    set(BIN_NAME perf_${OP_NAME})
    add_executable(${BIN_NAME} src/${BIN_NAME}.cpp)
    target_include_directories(${BIN_NAME} PRIVATE include ${CANN_INCLUDE_DIRS})
    target_link_libraries(${BIN_NAME} PRIVATE ${COMMON_LINK_LIBRARIES} dl)
    # 不链接 libcust_opapi.so — 通过 dlopen 或 vendor 机制加载
endfunction()
```

### 6.2 链接策略

- **不链接任何 `libcust_opapi.so`** — 避免符号冲突
- 官方 API：通过 `libopapi.so` 链接（CMake 自动找到）
- 自定义 API：通过 vendor 机制在运行时路由，或通过 dlopen 手动加载

---

## 7. 编排脚本设计

### 7.1 接口

```bash
python3 run_benchmark.py \
    [--ops gelu,silu,layer_norm,matmul,batch_norm,matmul_softmax] \
    [-i 100] [-w 10] \
    [-o reports/benchmark_report.md] \
    [--skip-missing] \
    [--clean-vendors]
```

### 7.2 核心类

```python
class VendorManager:
    """CANN vendor 注册管理"""
    def install(op_names: List[str]) -> bool    # 安装 vendor
    def uninstall()                              # 卸载 vendor
    def uninstall_all()                          # 清理所有 vendor

class UnifiedBenchmarkRunner:
    """两阶段测试运行器"""
    def run_operator(op_name: str) -> List[Dict]:
        # Phase 1: install vendor → run -t official → custom kernel
        # Phase 2: uninstall vendor → run -t official → official kernel

class ReportGenerator:
    """Markdown 报告生成"""
```

### 7.3 报告格式

```markdown
# CANNBot 算子性能基准报告

## 执行摘要
| 算子 | 平均比值 | 评估 |
|------|---------|------|
| gelu | 0.53x | ⚠️ 明显落后 |
| silu | 0.98x | ✅ 持平 |
| ... | ... | ... |

## gelu
| Shape | 自定义 (ms) | 官方 (ms) | 比值 | 自定义 GFLOPS | 官方 GFLOPS |
|-------|------------|-----------|------|--------------|-------------|
| 67108864 (极大) | 1.7161 | 0.2916 | 0.17 | 391.06 | 2301.15 |
```

---

## 8. 关键工具

| 工具 | 用途 |
|------|------|
| `run_benchmark.py` | 统一编排脚本，两阶段测试 |
| `create_vendors.sh` | Vendor 安装/卸载/状态查看 |
| `build.sh` | 编译所有测试二进制 |

### create_vendors.sh 用法

```bash
bash create_vendors.sh install          # 安装所有 vendor
bash create_vendors.sh install gelu     # 仅安装 gelu
bash create_vendors.sh uninstall        # 卸载所有 vendor
bash create_vendors.sh status           # 查看状态
```

---

## 9. 已知限制

1. **vendor 安装影响全局**：安装 vendor 后，同一进程中所有 `aclnnXxx` 调用都路由到自定义 kernel。无法在同一进程中同时对比自定义和官方。

2. **两阶段测试的进程隔离**：自定义和官方测试在不同进程中执行，无法做精度对比（L2 误差）。精度验证需要单独的精度测试程序。

3. **vendor 名称冲突**：matmul 的 deepseek 和 glm 项目都使用 `matmul_custom` 作为 vendor_name，无法同时安装。

---

*设计文档由 CANNBot 性能基准测试框架维护*
