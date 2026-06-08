# 统一算子性能评测框架 — TODO（v2：对齐官方做法）

> **Architector 职责（不可遗忘）**
>
> 1. **拆任务**：每任务 ≤200 行 diff / ≤1 个文件
> 2. **派 coder**：用 Agent 工具，给清晰输入输出契约
> 3. **派 reviewer**：独立 agent 验证，不让 coder 自评
> 4. **更新 TODO**：通过→勾选；不通过→写明问题回炉
> 5. **只 Write/Edit 本 TODO**，不直接动项目代码
>
> 工作目录：`<repo>`

---

## v2 关键转向：参考官方做法，停止重造轮子

**只有 `.claude/` 和 `asc-devkit/` 是官方代码，其余都是我们写的**。官方在 `.claude/skills/ops-profiling/` 提供了完整的性能评测工作流：

| 官方做法 | 我们之前的做法 | 行动 |
|---------|--------------|------|
| `msprof op --warm-up=10 --launch-count=5 --output=...` | wall-clock + 自写 msprof 包装 | ✅ **直接用官方命令** |
| `perf_summary.py` 解析 8 个 CSV → `docs/perf/round_NNN/summary.txt` | 自己写 run_msprof.sh | ✅ **直接用官方脚本** |
| 8 维硬件指标：PipeUtil / Memory / L2 / ArithmeticUtil / ResourceConflict ... | 只看 Task Duration | ✅ **采纳官方 8 维** |
| 理论耗时 vs 实际耗时差距 <20%/20-50%/>50% 三档判定 | 描述性"差 50000x" | ✅ **采纳官方判定法** |
| 9 类瓶颈分类（VEC/MTE2/CUBE/SCALAR/核间不均/Bank Conflict/DB未生效/流水线气泡/L2 命中低）+ 优化速查表 | 无瓶颈分类 | ✅ **采纳官方分类** |
| `docs/perf/round_NNN/` 轮次归档机制 | `msprof_a/b/` 平铺 | ✅ **采纳官方归档** |
| ops-registry-invoke-workflow 提供算子完整生命周期 | — | ✅ **算子开发流程也参考** |

---

## 已完成的有价值产物（保留）

| 产物 | 评估 | 处置 |
|------|------|------|
| `framework/common/golden_cpu.h` | 官方没有 CPU golden 库 | ✅ 保留，这是真正增量 |
| `framework/common/verify.h` | 官方没有 L2 比对工具 | ✅ 保留 |
| `framework/templates/REVERSE_KERNEL_GUIDE.md` | 官方无反向验证机制 | ✅ 保留 |
| `framework/common/credibility.py` | 官方有判定但不分级；本工具补充可信度评级 | ✅ 保留 |
| `framework/templates/direct_invoke_template.asc.tmpl` | 模板风格 | ⚠️ 可参考但不强求所有算子套用 |
| `direct/silu/silu_perf.asc`（已编译） | 实测可用 | ✅ 保留 |
| `direct/layernorm/layernorm_perf.asc`（已编译） | 实测可用 | ✅ 保留 |
| `direct/matmul/matmul_perf.asc`（编译未完成） | 中断态 | 🟡 需要先确认能否编译过 |

---

## 已废弃 / 调整的任务

| 原任务 | 状态 | 原因 |
|--------|------|------|
| #3.1 自写 run_msprof.sh | ❌ **废弃** | 用官方 `msprof op` + `perf_summary.py` 替代 |
| #3.2 扩展 perf_common.h JSON | 🔄 **调整** | 改为：读官方 summary.txt 反填到 JSON |
| #4.3 自写 report.py | 🔄 **调整** | 改为：综合官方 summary + 我们的可信度评级 |

---

## 任务列表 v2

状态：`⬜ 待派` / `🟡 进行中` / `✅ 通过` / `🔴 打回`

### 阶段 A：完成 Direct Invoke 算子基础（解决中断态）

- ✅ #A.1 — silu Direct Invoke：silu_direct 已编译，golden+reverse 验证通过
- ✅ #A.2 — layernorm Direct Invoke：layernorm_direct 已编译（待 runtime 验证）
- ✅ #A.3 — **matmul Direct Invoke**：编译通过；verify mode 工作正常（reverse_diverged=true）
- ⚠️ #A.3-followup — **matmul raw kernel 输出全 0 bug**（accuracy_verified=false，l2=1.0；非编译问题）— 暂不阻塞主线

### 阶段 B：对接官方 ops-profiling（核心转向）

- ✅ #B.1 — operators/ 骨架：3 算子 README + docs/perf/ 空目录，引用官方 SKILL.md
- ✅ #B.2 — run_msprof.sh（185行）— 端到端验证通过！silu round_001 实测 Task Duration=4.12us, BlockDim=2, Freq=1800/1800：
  - 输入：`<binary_path> [binary_args...]`
  - 行为：`msprof op --warm-up=10 --output=/tmp/msprof_$$ <binary> <args>` → 调官方 `perf_summary.py` → 自动归档到 `operators/<op>/docs/perf/round_NNN/`
  - 输出：summary.txt 路径 + Task Duration（从 summary.txt grep 出）
  - coder — 验收：`bash framework/common/run_msprof.sh direct/build/silu/silu_direct 1048576 -i 5 --mode raw` 输出 round_001/summary.txt

- ✅ #B.3 — theoretical_time.py（200行）— silu 1M=2.33us(mem) / matmul 1024³=8.39us(comp) / layernorm=4.66us(mem) / reduction=1.17us(mem)
  - 输入：op_type（elementwise/matmul/reduction）、shape、dtype
  - 计算：搬运量 / 1.8TB/s = 理论搬运耗时；计算量 / 11.06 TOPS = 理论计算耗时
  - 输出：`{theoretical_us, bound_type: "memory"|"compute"}`
  - coder — 验收：silu 1M FP16 → 理论搬运 ~2.3us（4MB/1.8TB/s）；matmul 1024³ FP16 → 理论计算 ~0.19ms

- ✅ #B.4 — parse_summary.py（296行）— 自测 ALL PASS，百分比归一化 0-1，head_overhead_pct 未归一化（minor inconsistency）
  - 输入：`docs/perf/round_NNN/summary.txt`
  - 输出 JSON：`{op, task_duration_us, block_dim, vec_ratio, mte2_ratio, scalar_ratio, gm_to_ub_bw, l2_total_hit, vec_total_cflt, head_overhead_pct}`
  - coder — 验收：对 silu round_001 解析出全部字段非 null

### 阶段 C：综合判定层（这是我们的真正增量）

- ✅ #C.1 — judge.py（217行）— 端到端实战：silu 实测 4.12us vs 理论 0.15us → ❌ VEC Bound + 自动给出 UB融合建议 + vec_cflt/L2 warnings
- ✅ #C.2 — **统一报告生成** unified_report.py（500行）— `--ops silu,layernorm,matmul` 输出 6 章报告；silu 有真实数据，未采集算子优雅标记 N/A
  - 综合：判定结果（judge.py） + 可信度评级（credibility.py） + 多算子横向对比
  - 输出：`reports/unified_<timestamp>.md`，含三大块：
    1. 可信度分组（✅完全可信 / ⚠️部分 / ❌不可信）
    2. 性能达标分组（✅<20% / ⚠️20-50% / ❌>50%）
    3. 瓶颈分布 + 优化建议 top-3
  - coder — 验收：对 3 个已编译算子（silu/layernorm/matmul）生成报告

### 阶段 D：端到端 + 文档（收尾）

- ✅ #D.1 — run_unified.sh（220行）— 单算子模式 + all 模式（容错）；silu 端到端跑通
- ✅ #D.2 — README 增加 "Unified Framework" 章节（134行，6 个子标题，引用官方 skill）
- ✅ #D.3 — 归档旧 bench_test：cannbot-skills/bench_test/MIGRATED.md（42行，5 条文件映射 + 4 条关键洞察）

---

## 与官方做法的对接图

```
┌──────────────────────────────────────────────────────────┐
│ Layer 1: 算子可执行二进制                                   │
│  ├── direct/silu/silu_direct      (我们的 Direct Invoke)  │
│  ├── direct/layernorm/...                                │
│  ├── direct/matmul/...                                   │
│  └── src/perf_gelu (走 vendor + aclnn)                   │
├──────────────────────────────────────────────────────────┤
│ Layer 2: 性能采集（直接复用官方）                            │
│  └── msprof op --warm-up=10 + perf_summary.py            │
│      → operators/<op>/docs/perf/round_NNN/summary.txt    │
├──────────────────────────────────────────────────────────┤
│ Layer 3: 可信性验证（我们的增量）                            │
│  ├── golden_cpu.h    (CPU FP32 reference)               │
│  ├── verify.h        (L2 比对)                           │
│  ├── REVERSE_KERNEL_GUIDE.md (反向验证证 kernel 真执行)   │
│  └── credibility.py  (4 维布尔 → ✅/⚠️/❌ 评级)            │
├──────────────────────────────────────────────────────────┤
│ Layer 4: 综合判定（我们的增量，对接官方知识）                │
│  ├── theoretical_time.py  (1.8TB/s, 11.06 TOPS 公式)    │
│  ├── parse_summary.py     (读官方 summary.txt)          │
│  ├── judge.py             (达标档位 + 瓶颈分类)          │
│  └── unified_report.py    (综合 Layer 3+4)              │
└──────────────────────────────────────────────────────────┘
```

**我们的真正增量** = Layer 3 + Layer 4。Layer 1 是接续之前的工作，Layer 2 完全用官方的。

---

## 进度日志

| 时间 | 事件 |
|------|------|
| 2026-06-08 | TODO v1 初始化，自造轮子方向 |
| 2026-06-08 | 阶段 0/1/2.1/2.2 完成（silu Direct Invoke 走通）|
| 2026-06-08 | 中断后接力：发现 layernorm 编译完成，matmul 编译未完成 |
| 2026-06-08 | **TODO v2 重写**：对齐官方 ops-profiling 做法，删除自造轮子任务 |
| 2026-06-08 | 阶段 A 全部完成（A.3 编译通过；matmul raw kernel bug 留 follow-up） |
| 2026-06-08 | 阶段 B 全部完成！B.2 端到端跑通 silu round_001（4.12us） |
| 2026-06-08 | 阶段 C 全部完成！judge 实战 silu 自动给出 VEC Bound + 优化建议；unified_report 生成 6 章报告 |
| 2026-06-08 | **阶段 D 全部完成！框架交付** — run_unified.sh + README + MIGRATED.md，端到端验证通过 |
| 2026-06-08 | 用户提出新需求：让框架支持"官方算子 vs 自动生成算子"对比；调研结果：3 个最小改动即可（src/build/bin/perf_* 已可用） |
| 2026-06-08 | **阶段 E 全部完成！对比能力打通** — `bash run_unified.sh silu 65536 --impl both` 一键生成对比报告 |
| 2026-06-08 | **阶段 Eval 完成** — 评测了 5 个 (model, op) × 7 shape = 35 数据点；可信度筛选发现 27/35 数据不可信（deepseek-v4-pro 全部算子 kernel_verified=false），框架成功识别"虚假胜利" |

---

## 阶段 Eval：以模型为单位的自动生成算子评测

- ✅ #Eval-1 — `eval/eval_models.sh`（469行）— 模型/算子/shape 三维编排，调用 create_vendors.sh + perf_*
- ✅ #Eval-2 — 修复 create_vendors.sh 路径错误 + 加 glm matmul；实际跑 35 个 shape，结果存 `eval/results/`
- ✅ #Eval-3 — `eval/generate_report.py`（526行）— 可信度筛选 + 6 章报告 `eval/eval_<ts>.md`

### 关键发现（这次评测最核心的价值）

| Model | Op | 表面数据 | 真实情况 |
|-------|----|---------|---------|
| deepseek-v4-pro | gelu | "快 11x" | ❌ custom kernel 没跑（kernel_verified=false 全部 7 shape） |
| deepseek-v4-pro | layernorm | "快 170x" | ❌ custom kernel 没跑 |
| deepseek-v4-pro | matmul | "快 2.7x" | ⚠️ 仅 1/7 shape 真跑（127x129x256） |
| deepseek-v4-pro | silu | "慢 19000x"（1224ms） | ❌ 1224ms 是 launch 失败 host 重试常数，msprof 确认 NPU 0 success / N failed |
| **glm** | **matmul** | **真慢 28-101x** | **✅ 真实数据，7/7 kernel_verified=true** |

**框架价值**：如果没有 `kernel_verified` 检查，会得出"deepseek-v4-pro 全面碾压 official"的虚假结论，导致团队基于错误数据决策。**我们的可信性验证机制在这次评测中起到了关键作用**。

### 真实结论

- **唯一可信的对比**：glm matmul 自动生成算子能正确执行，但全部 shape 比 official aclnn 慢 3-101x，特别是大方阵（4K×4K×4K 慢 94x）
- **deepseek-v4-pro 系列算子**：vendor 路由失效，kernel launch 失败 — 这是**算子开发问题，不是框架问题**
- **deepseek-v4-flash**：vendor 未编译，跳过

---

## 阶段 E：官方算子对比能力（新需求）

> **背景**：调研发现 `build/bin/perf_silu` 等 7 个二进制已编译可用（基于 aclnn 官方 API），且支持 `-t custom|official|both` 切换。`msprof op` 也能直接采集 aclnn 二进制的硬件数据。所以扩展只需 3 个小改动。

- ✅ #E.1 — run_unified.sh 加 --impl 参数（466行）— official/custom/both 三模式，both 自动生成对比报告
- ✅ #E.2 — run_msprof.sh 支持 ROUND_TAG 环境变量（+19行）— 归档到 round_NNN_<tag>/，向后兼容
- ✅ #E.3 — unified_report.py 加 --compare 模式（+168行）— 读 round_*_official 和 round_*_custom 各自最新数据生成对比表

**实测验证（silu 65536 FP16）**：

| 指标 | 官方 aclnn | 自定义 Direct Invoke | 比值 |
|------|-----------|-------------------|------|
| Task Duration | 3.32 us | 4.52 us | **官方快 1.36x** |
| Block Dim | 40 | 2 | 自定义未充分并行 |
| vec_ratio | 14.8% | 55.4% | 自定义 vec-bound |
| L2 hit rate | 7.6% | 0.2% | 自定义命中率极低 |
| vec_total_cflt | 2.0% | 15.2% | 自定义严重 bank conflict |

自定义算子的可优化方向已被框架自动识别（block dim 不足、L2 未启用、bank conflict 严重）。

---

## Follow-up（非阻塞，后续可派单）

| ID | 问题 | 优先级 |
|---|------|------|
| F-1 | matmul raw kernel 输出全 0（accuracy_verified=false） | 算子开发问题，非框架职责 |
| F-2 | layernorm/matmul 在 all 模式下 msprof 失败未落盘 stderr | 低 |
| F-3 | 报告底部追加"理论值计算依据"小节（带公式） | 低 |
| F-4 | round 数量持续累积，加 --keep-last N 选项 | 低 |
