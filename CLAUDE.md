# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

CANN 自定义算子与官方算子性能对比测试框架。在 Ascend 910B3 NPU 上，使用 NPU 端 `aclrtEvent` 精确计时，通过 **两阶段 vendor 路由** 机制对比自定义 Ascend C 算子与 CANN 内置算子的真实 kernel 执行性能。

## Build & Run Commands

```bash
# 构建
bash build.sh

# 单算子统一评测（推荐入口；自动两阶段对比 official vs custom）
bash run_unified.sh silu 65536 --impl both

# 全部已编译算子
bash run_unified.sh all --impl both

# 跨模型批量评测（vendor 来自外部项目，参见 eval/README.md）
bash eval/eval_models.sh deepseek-v4-pro
python3 eval/generate_report.py

# 单独运行测试二进制
./build/bin/perf_gelu "67108864" -t official -i 100 -w 10
./build/bin/perf_silu "67108864" -t official -i 100 -w 10
./build/bin/perf_layer_norm "1024,1024" "1024" -t official -i 100 -w 10
./build/bin/perf_matmul 1024 1024 1024 -t official -i 50 -w 5
./build/bin/perf_batch_norm 4 64 112 112 -t official -i 50 -w 5
./build/bin/perf_matmul_softmax 1024 1024 1024 -t official -i 50 -w 5

# Vendor 管理
bash create_vendors.sh install          # 安装所有 vendor
bash create_vendors.sh install gelu     # 仅安装 gelu
bash create_vendors.sh uninstall        # 卸载所有 vendor
bash create_vendors.sh status           # 查看状态
```

## Architecture

### 两阶段 Vendor 路由测试

核心机制：通过 CANN vendor 目录控制 `aclnnXxx` 调用实际执行的 kernel。

- **Phase 1 (Custom)**：安装 vendor → 运行 `-t official` → `liboptiling.so` 路由到自定义 kernel → NPU 执行
- **Phase 2 (Official)**：卸载 vendor → 运行 `-t official` → `liboptiling.so` 路由到官方 kernel → NPU 执行

```
run_unified.sh
  ├── VendorManager.install()     → 复制 vendor 到 ${ASCEND_HOME_PATH}/opp/vendors/
  ├── 运行 perf_xxx -t official   → 自定义 kernel 在 NPU 上执行
  ├── VendorManager.uninstall()   → 删除 vendor 目录
  └── 运行 perf_xxx -t official   → 官方 kernel 在 NPU 上执行
```

### 关键文件

| 文件 | 说明 |
|------|------|
| `run_unified.sh` | 主入口：单算子统一评测（两阶段 + 综合报告） |
| `eval/eval_models.sh` | 跨模型批量评测入口（详见 `eval/README.md`） |
| `create_vendors.sh` | Vendor 安装/卸载/状态管理 |
| `include/perf_common.h` | 公共工具：NpuTimer、dlopen 工具、Shape 工具、FP16 转换、JSON 输出 |
| `src/perf_*.cpp` | 各算子测试二进制 |
| `configs/*.json` | 各算子测试配置（shape、FLOPs 系数） |
| `framework/common/` | 可信性 + 综合判定模块（详见 `framework/README.md`） |
| `reports/*.md` | 生成的对比报告 |

### 外部项目依赖

自定义算子编译产物位于各 `cannbot_test_claude_*` 项目的 `build/_CPack_Packages` 中：

| 算子 | vendor_name | 项目 |
|------|-------------|------|
| gelu | gelu_custom | cannbot_test_claude_deepseek_gelu/operators/gelu |
| silu | silu_custom | cannbot_test_claude_deepseek_silu/operators/silu |
| layer_norm | layer_norm_custom | cannbot_test_claude_glm_layernorm/operators/layer_norm |
| matmul | matmul_custom | cannbot_test_claude_deepseek_matmul/operators/matmul |
| batch_norm | batchnorm_custom | cannbot_test_claude_deepseek/operators/batchnorm |
| matmul_softmax | matmul_softmax_custom | cannbot_test_claude_deepseek/operators/matmul_softmax |

## Conventions

- 所有测试数据类型为 FP16
- GFLOPS 计算：Gelu=10, Silu=8, LayerNorm=15, Matmul=2×M×N×K, BatchNorm=12, MatmulSoftmax=2×M×N×K+3×M×N
- 比值定义：`ratio = 官方耗时 / 自定义耗时`，>1 表示自定义更快
- Vendor 目录位置：`${ASCEND_HOME_PATH}/opp/vendors/`
- Python 脚本仅依赖标准库

## Vendor 验证工具

```bash
# 构建验证工具
cd build && cmake .. && make -j verify_accuracy

# 手动验证单个算子
./build/bin/verify_accuracy gelu "67108864" /tmp/gelu_official.bin save   # 无 vendor
bash create_vendors.sh install gelu                                        # 安装 vendor
./build/bin/verify_accuracy gelu "67108864" /tmp/gelu_custom.bin save     # 有 vendor
bash create_vendors.sh uninstall gelu                                      # 卸载 vendor
./build/bin/verify_accuracy compare /tmp/gelu_official.bin /tmp/gelu_custom.bin  # 对比
```

## 已知问题（2026-06-07 验证）

参考 `eval/eval_20260608_165203.md` 中的可信度筛选结果（27/35 数据被判定不可信）。

| 算子 | vendor 生效？ | 性能数据可信？ | 问题 |
|------|:----------:|:----------:|------|
| gelu | ✅ | ✅ | 自定义 kernel 比官方慢 6x，需优化 |
| silu | ❌ | ❌ | vendor 未生效，silu 无内置 TBE kernel |
| matmul | ❌ | ❌ | vendor 未生效，matmul 无内置 TBE kernel |
| layer_norm | ❌ | ❌ | kernel_verified=false（有/无 vendor 均为 false） |
| batch_norm | ❌ | ❌ | kernel_verified=false，aclnn API 报错 561103 |
| matmul_softmax | ❌ | ❌ | 无标准 CANN API 可对比 |

**根因**：vendor tiling 覆盖机制只对有内置 TBE 预编译 kernel 的算子有效（如 gelu）。silu/matmul 在 CANN 9.0.0 中走其他执行路径，vendor 无法拦截。

### TBE 路径 vs adv_api 路径判定

```bash
# 检查算子是否在 TBE 路径（存在 → vendor 可用）
ls ${ASCEND_HOME_PATH}/opp/built-in/op_impl/ai_core/tbe/kernel/ascend910b/ops_legacy/<op>/
```

- **TBE 路径**（ops_legacy/）：gelu, relu, sigmoid, tanh, add, mul, div → vendor 注册有效
- **adv_api 路径**：silu, softmax, layernorm, batch_norm, matmul, matmul_softmax → vendor 无效，需用 `<<<>>>` 直调
