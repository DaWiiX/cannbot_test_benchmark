# 统一算子性能评测报告

**生成时间**: 2026-06-08 15:53:10
**算子数量**: 1
**测试环境**: Atlas A2/A3, CANN 9.0.0

---

## 1. 总览

| 算子 | 路径 | 实测 (us) | 理论 (us) | 差距 | 性能档位 | 可信度 | 主瓶颈 |
|------|------|----------|----------|------|---------|--------|--------|
| silu | Direct Invoke | 4.12 | 0.15 | 2729% | ❌ | ✅ | VEC |

---

## 2. 按可信度分组

### ✅ 完全可信（1 个）
- **silu** — 三层验证全通过

### ⚠️ 部分可信（0 个）
- （空）

### ❌ 不可信（0 个）
- （空）

### 未采集（0 个）
- （空）

---

## 3. 按性能档位分组

### ✅ 完全达标（差距 <20%）（0 个）
- （空）

### ⚠️ 有优化空间（20-50%）（0 个）
- （空）

### ❌ 严重瓶颈（>50%）（1 个）
- **silu**: 实测 4.12us / 理论 0.15us （差距 2729%）
  - 主瓶颈: VEC (vec_ratio=55.4% 是最高占比)
  - 优化建议 top 3:
    1. UB 融合：减少 GM 往返（优先级最高，预期 20-50% 提升）
    2. 减少 Cast：检查 fp16/fp32 转换占比
    3. 融合指令：合并 mul+add 等可融合序列
  - Warnings:
    - vec_total_cflt 15.2% > 15% 严重
    - L2 命中率 0.2% < 50%，考虑 CacheMode

### 未采集（0 个）
- （空）

---

## 4. 瓶颈分布

| 瓶颈类型 | 算子数 | 算子列表 |
|---------|--------|---------|
| VEC | 1 | silu |
| MTE2 | 0 | — |
| CUBE | 0 | — |
| SCALAR | 0 | — |
| BALANCED | 0 | — |

---

## 5. 各算子详细数据

### silu

**测试路径**: Direct Invoke (`direct/build/silu/silu_direct`)
**Shape**: 65536 (FP16)
**采集**: msprof op --warm-up=10 --launch-count=5 (round_001)

| 指标 | 值 |
|------|---|
| Task Duration | 4.12 us |
| Block Dim | 2 |
| Frequency | 1800.0/1800.0 MHz |
| 理论耗时 | 0.15 us (memory bound) |
| 实际/理论差距 | 2729% (❌ 严重瓶颈(>50%)) |

| 流水线占比 | avg |
|----|---|
| vec_ratio | 55.4% |
| mte2_ratio | 23.0% |
| mte3_ratio | 18.2% |
| scalar_ratio | 7.3% |
| cube_ratio | 0.0% |

| 资源 | avg |
|----|---|
| GM→UB BW usage | 7.4% |
| L2 hit rate | 0.2% |
| vec_total_cflt | 15.2% |
| head_overhead | 0.0% |

**可信度**: ✅ (三层验证全通过)
**瓶颈**: VEC (vec_ratio=55.4% 是最高占比)
**优化建议**:
1. UB 融合：减少 GM 往返（优先级最高，预期 20-50% 提升）
2. 减少 Cast：检查 fp16/fp32 转换占比
3. 融合指令：合并 mul+add 等可融合序列

**Warnings**:
- vec_total_cflt 15.2% > 15% 严重
- L2 命中率 0.2% < 50%，考虑 CacheMode

---

## 6. 数据可信度说明

本报告综合了四种数据源：
1. **官方 msprof op** — Atlas A2/A3 硬件级 profiling (8 CSV)
2. **官方 perf_summary.py** — CSV 解析与归档（`.claude/skills/ops-profiling/`）
3. **CPU FP32 Golden** — `framework/common/golden_cpu.h`（silu/gelu/relu/matmul/layernorm）
4. **Reverse Kernel 反向验证** — 确认 kernel 真实执行而非路由到官方

判定规则照搬官方 `.claude/skills/ops-profiling/SKILL.md` §4 + `references/optimization_quickref.md`。
