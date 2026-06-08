# CANN Operator Performance Benchmark

通用、多维、可信的 NPU 算子性能评测框架（自定义算子 vs CANN 官方算子）。

## 快速上手（外部用户）

### 前置依赖
1. CANN >= 9.0.0 已安装并 `source set_env.sh`
2. Atlas A2/A3 NPU 硬件
3. Python 3.8+

### 构建
```bash
# 编译 aclnn perf 二进制（用于官方算子评测）
bash build.sh

# 编译 Direct Invoke 二进制（用于 adv_api 自定义算子评测）
cd direct && bash build_direct.sh && cd ..
```

### 一键评测
```bash
# 评测单算子 (自定义 vs 官方)
bash run_unified.sh silu 65536 --impl both

# 评测全部已编译算子
bash run_unified.sh all --impl both
```

### 评测外部 vendor 算子
参考 `eval/eval_models.sh`，需要：
1. 设置 `EXT_PROJECTS_ROOT=/path/to/external/cannbot_test_claude_*`
2. 跑 `bash eval/eval_models.sh <model_name>`
3. 生成报告：`python3 eval/generate_report.py`

## 目录结构

```
cannbot_test_benchmark/
├── include/
│   └── perf_common.h       # 公共头文件（NPU 计时器、执行验证、JSON 输出）
├── src/
│   ├── perf_gelu.cpp       # Gelu 性能测试程序
│   ├── perf_silu.cpp       # Silu 性能测试程序
│   ├── perf_layer_norm.cpp # LayerNorm 性能测试程序
│   └── perf_matmul.cpp     # Matmul 性能测试程序
├── configs/
│   ├── gelu.json           # Gelu 测试配置
│   ├── silu.json           # Silu 测试配置
│   ├── layer_norm.json     # LayerNorm 测试配置
│   └── matmul.json         # Matmul 测试配置
├── scripts/
│   └── benchmark_runner.py # Python 测试框架
├── reports/                 # 性能报告输出目录
├── build.sh                 # 构建脚本
├── run_benchmark.sh         # 运行脚本
└── CMakeLists.txt          # CMake 配置
```

## 使用方法

### 1. 构建

```bash
bash build.sh
```

### 2. 运行全部测试

```bash
bash run_benchmark.sh
```

### 3. 运行指定算子测试

```bash
bash run_benchmark.sh --operators gelu,silu
```

### 4. 单独运行某个测试程序

```bash
# Gelu
./build/bin/perf_gelu "67108864" 100 10

# Silu
./build/bin/perf_silu "67108864" 100 10

# LayerNorm
./build/bin/perf_layer_norm "1024,1024" "1024" 100 10

# Matmul
./build/bin/perf_matmul 1024 1024 1024 50 5
```

## 测试方法

### Vendor Plugin 路由控制

- **测试自定义算子**：保持 vendor 目录存在，`aclnnGelu` 会路由到 vendor 实现
- **测试官方算子**：临时重命名 vendor 目录，`aclnnGelu` 会路由到 CANN 内置实现

### NPU 端精确计时

使用 `aclrtEvent` 进行 NPU 端计时，避免 Host 端计时受 CPU 调度影响：

```cpp
NpuTimer timer(stream);
timer.Start();
aclnnGelu(workspace, wsSize, executor, stream);
timer.Stop();
float ms = timer.ElapsedMs();
```

### Kernel 执行验证

在输出缓冲区预填充标记值，验证 Kernel 确实执行：

```cpp
FillOutputMarkerFloat16(devOutput, bytes, stream);
// ... 执行 Kernel ...
bool verified = VerifyKernelExecutedFloat16(devOutput, bytes, elems, stream);
```

## Unified Performance Evaluation Framework

> 在官方 `ops-profiling` skill 之上，叠加可信性验证 + 综合判定能力的算子性能评测框架。

### 设计原则

**算子执行路径分流**（已通过实测验证）：
- **TBE 路径**（gelu/relu/sigmoid/tanh/add/mul）→ vendor 路由 + `src/perf_<op>.cpp` 走 aclnn API
- **adv_api 路径**（silu/matmul/layernorm/batchnorm/matmul_softmax/flash_attention）→ `direct/<op>/` Direct Invoke

> 为什么需要分流？因为 `vendor_verification_report.md` 已证实：vendor 路由对 adv_api 算子无效，必须用 Direct Invoke 才能拿到真实自定义 kernel 的性能数据。

### 三层可信度验证

| 层 | 工具 | 作用 |
|---|------|------|
| 性能采集 | 官方 `msprof op` + `perf_summary.py` | 8 个 CSV 硬件指标 |
| 精度验证 | `framework/common/golden_cpu.h` + `verify.h` | CPU FP32 Golden + L2 误差 |
| 反向验证 | `framework/templates/REVERSE_KERNEL_GUIDE.md` | 改 kernel 计算证它真在执行 |

可信度评级（`framework/common/credibility.py`）：
- 三层全通过 — 数据完全可信
- 部分通过 — 参考使用
- 关键验证失败 — 数据不可信

### 性能档位判定

按官方 `.claude/skills/ops-profiling/SKILL.md` §4 规则：
- 完全达标：实际/理论差距 <20%
- 有优化空间：20-50%
- 严重瓶颈：>50%

瓶颈分类（VEC/MTE2/CUBE/SCALAR/BALANCED）+ 自动优化建议来自官方 `optimization_quickref.md`。

### 快速上手

**前置条件**：
- 已加载 CANN 环境（`source <CANN>/set_env.sh`）
- 已编译 Direct Invoke 算子：`cd direct && bash build_direct.sh`

**一键测试单算子**：
```bash
bash run_unified.sh silu 65536 --mode raw
# 自动：编译检查 → msprof 采集 → 归档 → 判定 → 生成报告
# 输出：reports/unified_silu_<timestamp>.md
```

**一键测试所有算子**：
```bash
bash run_unified.sh all
# 输出：reports/unified_all_<timestamp>.md（含 3 个算子的综合报告）
```

**单独使用各组件**：
```bash
# 1. 仅采集（薄包装 msprof + 官方 perf_summary.py）
bash framework/common/run_msprof.sh silu direct/build/silu/silu_direct 65536 --mode raw

# 2. 解析 summary.txt
python3 framework/common/parse_summary.py operators/silu/docs/perf/round_001/summary.txt

# 3. 算理论耗时
python3 framework/common/theoretical_time.py

# 4. 综合判定
python3 framework/common/judge.py

# 5. 生成报告
python3 framework/common/unified_report.py --ops silu,layernorm,matmul
```

### 目录结构

```
.claude/                          # 官方 skills/agents（参考标准）
└── skills/ops-profiling/         # 官方性能采集工作流
    ├── SKILL.md                  # 6 步工作流 + 判定标准
    ├── references/               # CSV 字段 + 瓶颈速查
    └── scripts/perf_summary.py   # 8 CSV 归档 + 摘要生成

asc-devkit/                       # 官方算子示例参考

framework/                        # 我们的可信性 + 判定增量
├── common/
│   ├── golden_cpu.h              # CPU FP32 reference
│   ├── verify.h                  # L2 比对工具
│   ├── credibility.py            # 可信度评级
│   ├── theoretical_time.py       # 理论耗时计算 (1.8TB/s / 11.06TOPS)
│   ├── parse_summary.py          # 解析官方 summary.txt
│   ├── judge.py                  # 性能档位 + 瓶颈分类 + 建议
│   ├── unified_report.py         # 综合报告生成器
│   └── run_msprof.sh             # msprof 采集薄包装
├── templates/
│   ├── REVERSE_KERNEL_GUIDE.md   # 反向验证 kernel 编写
│   └── direct_invoke_template.asc.tmpl
└── routing/                      # 算子路径分流（规划中）

direct/                           # Direct Invoke 测试（adv_api 算子专用）
├── silu/   {op_host/, op_kernel/, CMakeLists.txt}
├── matmul/
├── layernorm/
└── build_direct.sh

src/                              # 现有 aclnn perf（TBE 算子专用）
├── perf_gelu.cpp                 # vendor 路由有效
├── perf_silu.cpp                 # vendor 无效，建议改用 direct/silu/
└── ...

operators/                        # 官方约定的性能数据归档
├── silu/docs/perf/round_NNN/
│   ├── summary.txt               # 由 perf_summary.py 生成
│   └── *.csv (8 个)              # 硬件指标原始数据
└── ...

reports/                          # 统一报告输出
├── baseline_2026-06-08/          # 改造前基线
└── unified_*.md                  # 各次评测报告
```

### 与官方做法的关系

本框架**不重复发明**官方已有的能力：
- 性能采集 → 直接用 `msprof op` + `perf_summary.py`
- 瓶颈分类规则 → 直接照搬 `.claude/skills/ops-profiling/SKILL.md`
- 8 CSV 字段定义 → 用 `references/csv_fields_reference.md`
- 优化建议 → 用 `references/optimization_quickref.md`

我们的**真正增量**：
1. **CPU Golden 库** — 官方无 CPU reference 实现
2. **Reverse Kernel 反向验证** — 证 kernel 真在执行（防被路由到官方）
3. **理论耗时自动计算** — 套官方公式但做成可编程模块
4. **达标自动判定** — 把官方判定规则做成 Python 可调用模块
5. **多算子综合报告** — 跨算子横向对比 + 按可信度/性能档位分组

## 支持的算子

| 算子 | 官方 API | 测试 Shape | FLOPs/元素 |
|------|---------|-----------|-----------|
| Gelu | aclnnGelu | 1D: 1K ~ 64M | 10 |
| Silu | aclnnSilu | 1D: 1K ~ 64M | 8 |
| LayerNorm | aclnnLayerNorm | 2D: 1Kx1K ~ 8Kx4K | 15 |
| Matmul | aclnnMatmul | MxKxN: 1Kx1Kx1K ~ 8Kx8Kx1K | 2*M*N*K |

## 输出格式

### JSON 输出（单次测试）

```json
{
  "op_name": "gelu",
  "shape": "67108864",
  "elems": 67108864,
  "avg_ms": 2.0810,
  "min_ms": 2.0500,
  "max_ms": 2.1200,
  "first_call_ms": 2.3000,
  "iters": 100,
  "gflops": 645.00,
  "kernel_verified": true,
  "op_type": "custom"
}
```

### Markdown 报告

生成的 `benchmark_report.md` 包含：
- 各算子性能对比表格
- 首次调用开销对比
- 汇总统计

## 依赖

- CANN 9.0.0+
- CMake 3.16+
- Python 3.8+
- nlohmann/json（自动下载）

## 注意事项

1. **首次运行**：首次调用官方算子可能有 Kernel 编译开销（~400ms），测试框架已包含预热
2. **环境变量**：确保设置 `ASCEND_HOME_PATH` 或 `ASCEND_TOOLKIT_HOME`
3. **Vendor 目录**：测试完成后会自动恢复 vendor 目录
