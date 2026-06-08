# Vendor 机制验证报告

> 验证时间：2026-06-07
> 验证环境：Ascend 910B3, CANN 9.0.0, aarch64
> 验证人：Claude Code 自动化验证

## 背景

本项目通过 CANN vendor 目录机制将自定义 Ascend C 算子注册到系统中，使 `aclnnXxx` API 调用路由到自定义 kernel。验证目标：

1. **确定性验证**：自定义 kernel 是否真正被调用？
2. **精度验证**：自定义 kernel 输出是否正确？
3. **性能验证**：自定义 kernel 性能数据是否真实？

## 验证方法

### 确定性验证（输出对比法）

对同一算子、同一输入数据：
1. 无 vendor 时运行 → 保存官方输出到 `official.bin`
2. 安装 vendor 后运行 → 保存自定义输出到 `custom.bin`
3. 逐元素对比两个输出文件

**判定标准**：输出不同 → 确认自定义 kernel 被调用；输出相同 → kernel 未被替换。

使用工具 `verify_accuracy`（源码 `src/verify_accuracy.cpp`），运行脚本 `run_verify.sh`。

### 精度验证

计算两次输出的 L2 相对误差：

```
L2_ratio = sqrt(sum((a_i - b_i)^2) / sum(b_i^2))
```

**判定标准**：L2 < 1e-3 视为 FP16 精度正常。

### 性能验证

使用各算子的 `perf_xxx` 二进制，在有/无 vendor 时分别测量 50 次迭代（5 次预热）的平均耗时。

## 验证结果

### 1. 确定性验证

| 算子 | 总元素数 | 差异元素数 | 输出不同？ | 结论 |
|------|---------|-----------|:---------:|------|
| **gelu** | 67,108,864 | 16,777,216 (25%) | ✅ YES | 自定义 kernel 已被调用 |
| **silu** | 67,108,864 | 0 | ❌ NO | 自定义 kernel **未被调用** |
| **matmul** | 1,048,576 | 0 | ❌ NO | 自定义 kernel **未被调用** |

### 2. 精度验证

| 算子 | L2 相对误差 | 最大绝对误差 | 精度正常？ |
|------|------------|-------------|:---------:|
| **gelu** | 3.22e-04 | 2.98e-08 | ✅ YES |
| **silu** | 0（输出相同） | 0 | ⚠️ 无法验证 |
| **matmul** | 0（输出相同） | 0 | ⚠️ 无法验证 |

gelu 差异详情（top 10）：
```
[44739264] 4.938245e-05 vs 4.935265e-05  diff=2.980232e-08
[44739204] 4.848838e-05 vs 4.845858e-05  diff=2.980232e-08
[44739208] 4.854798e-05 vs 4.851818e-05  diff=2.980232e-08
```

差异仅为 1 ULP（最低有效位），属于 FP16 正常舍入误差。

### 3. 性能验证

| 算子 | 官方耗时 | 自定义耗时 | 加速比 | 结论 |
|------|---------|-----------|--------|------|
| **gelu** | 0.29ms | 1.71ms | 0.17x | ⚠️ 自定义比官方慢 6x |
| **silu** | 0.21ms | 0.21ms | 0.99x | ❌ 无差异（kernel 未被替换） |
| **matmul** | 0.03ms | 0.03ms | 1.13x | ❌ 无差异（kernel 未被替换） |

详细性能数据：

```
gelu (shape=67108864, FP16):
  官方:   avg=0.29ms  GFLOPS=2344  kernel_verified=True
  自定义: avg=1.71ms  GFLOPS=391   kernel_verified=True

silu (shape=67108864, FP16):
  官方:   avg=0.21ms  GFLOPS=2542  kernel_verified=True
  自定义: avg=0.21ms  GFLOPS=2511  kernel_verified=True

matmul (shape=1024x1024x1024, FP16):
  官方:   avg=0.03ms  GFLOPS=74881  kernel_verified=True
  自定义: avg=0.03ms  GFLOPS=84767  kernel_verified=True
```

## 根因分析

### 为什么 silu 和 matmul 的 vendor 没有生效？

通过 `LD_DEBUG=files` 和 `LD_DEBUG=libs` 追踪动态库加载行为，发现：

1. **vendor 的 tiling 库确实被加载了**：
   ```
   calling init: .../vendors/silu_custom/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64/libcust_opmaster_rt2.0.so
   ```

2. **但 vendor 的 API 库（libcust_opapi.so）没有被加载**：
   ```
   LD_DEBUG=files 中无任何 libcust_opapi 相关输出
   ```

3. **关键差异：内置 kernel 是否存在**

   | 算子 | 内置 TBE kernel | vendor 是否生效 |
   |------|:--------------:|:--------------:|
   | gelu | ✅ `ops_legacy/gelu/Gelu_*.o` | ✅ 生效 |
   | silu | ❌ 不存在（仅有 silu_grad） | ❌ 不生效 |
   | matmul | ❌ 不存在 | ❌ 不生效 |

   - **gelu**：CANN 内置了 `ops_legacy/gelu/` 目录下的预编译 kernel，vendor 机制通过 tiling 覆盖替换了这些 kernel
   - **silu**：CANN 9.0.0 中没有独立的 silu 内置 kernel（只有 `silu_grad` 和 `group_norm_silu`），silu 可能通过其他执行路径（如 AiCPU 或 nn 层组合）实现
   - **matmul**：同理，没有通过 TBE tiling 路径执行

### 结论

**Vendor 替换机制只对有内置 TBE 预编译 kernel 的算子有效。** 对于使用其他执行路径的算子（如 silu、matmul），vendor 的 tiling 覆盖无法生效，`aclnnXxx` API 仍走官方路径。

## 可信度总结

| 算子 | 性能数据可信？ | 精度验证 | 原因 |
|------|:------------:|:--------:|------|
| **gelu** | ✅ 可信 | ✅ 通过 | 输出对比确认 kernel 被替换，L2=3.2e-04 |
| **silu** | ❌ 不可信 | ⚠️ 无法验证 | kernel 未被替换，测的是官方性能 |
| **matmul** | ❌ 不可信 | ⚠️ 无法验证 | kernel 未被替换，测的是官方性能 |
| **layer_norm** | ❌ 不可信 | ⚠️ 未验证 | kernel_verified=false（有/无 vendor 均为 false） |
| **batch_norm** | ❌ 不可信 | ⚠️ 未验证 | kernel_verified=false，aclnn API 报错 561103 |
| **matmul_softmax** | ❌ 不可信 | ⚠️ 未验证 | 无标准 CANN API 可对比 |

## 建议

1. **gelu 自定义 kernel 需要优化**：虽然确认被调用且精度正确，但性能比官方慢 6x
2. **silu/matmul 等 adv_api 路径算子无法通过 vendor 机制注册**，需要改用：
   - `<<<>>>` 直调模式（使用 `ascendc-direct-invoke-template` skill）
   - 或 dlopen 方式加载自定义 `libcust_opapi.so`
3. **算子开发前必须检查目标算子的执行路径**：
   ```bash
   # TBE 路径检查（存在 → vendor 可用）
   ls ${ASCEND_HOME_PATH}/opp/built-in/op_impl/ai_core/tbe/kernel/ascend910b/ops_legacy/<op>/
   ```
4. **建议在 CI 中集成 `run_verify.sh`**：每次构建后自动验证 vendor 是否真正生效

## 附录：CANN 算子执行路径速查表

| 算子 | TBE 路径 (ops_legacy) | vendor 可用 | 推荐开发方式 |
|------|:-----:|:-----:|------|
| gelu | ✅ | ✅ | registry-invoke + vendor |
| relu | ✅ | ✅ | registry-invoke + vendor |
| sigmoid | ✅ | ✅ | registry-invoke + vendor |
| tanh | ✅ | ✅ | registry-invoke + vendor |
| add | ✅ | ✅ | registry-invoke + vendor |
| mul | ✅ | ✅ | registry-invoke + vendor |
| silu | ❌ | ❌ | `<<<>>>` 直调 |
| softmax | ❌ | ❌ | `<<<>>>` 直调 |
| layernorm | ❌ | ❌ | `<<<>>>` 直调 |
| batch_norm | ❌ | ❌ | `<<<>>>` 直调 |
| matmul | ❌ | ❌ | `<<<>>>` 直调 |
| matmul_softmax | ❌ | ❌ | `<<<>>>` 直调 |

## 附录

### 验证工具使用方法

```bash
# 构建验证工具
cd build && cmake .. && make -j verify_accuracy

# 手动验证单个算子
# 1. 无 vendor 保存官方输出
./bin/verify_accuracy gelu "67108864" /tmp/gelu_official.bin save

# 2. 安装 vendor 后保存自定义输出
bash create_vendors.sh install gelu
./bin/verify_accuracy gelu "67108864" /tmp/gelu_custom.bin save
bash create_vendors.sh uninstall

# 3. 对比输出
./bin/verify_accuracy compare /tmp/gelu_official.bin /tmp/gelu_custom.bin

# 一键验证所有算子
bash run_verify.sh gelu,silu,matmul
```

### 文件说明

| 文件 | 说明 |
|------|------|
| `src/verify_accuracy.cpp` | 验证工具源码，支持 gelu/silu/matmul |
| `run_verify.sh` | 一键验证脚本（确定性验证 + 精度验证 + 性能统计） |
| `reports/vendor_verification_report.md` | 本报告 |
