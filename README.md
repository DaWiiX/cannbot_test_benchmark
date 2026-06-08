# cannbot_test_benchmark

通用、多维、可信的 NPU 算子性能评测框架。

在官方 `msprof op` + `perf_summary.py` 之上，叠加：
- **CPU Golden 精度验证**（防 silent corruption）
- **Reverse Kernel 反向验证**（防被路由到官方实现）
- **理论耗时自动判定**（按 `.claude/skills/ops-profiling/SKILL.md` §4 三档规则）
- **多算子综合报告**（跨算子横向对比 + 可信度评级）

## 三个评测入口

| 场景 | 入口 | 说明 |
|------|------|------|
| 评测单个算子 | `bash run_unified.sh <op> <shape> --impl both` | 跑 official + custom，自动生成对比 markdown |
| 评测多模型 vendor 算子 | `bash eval/eval_models.sh <model>` | 批量跑所有 shape，生成可信度筛选报告 |
| 单独跑 aclnn 二进制 | `./build/bin/perf_<op>` | 最底层入口，输出单行 JSON，给 CI/脚本调用 |

## 前置依赖

- CANN >= 9.0.0（`source $ASCEND_HOME_PATH/set_env.sh`）
- Atlas A2/A3 NPU
- Python 3.8+
- CMake 3.16+

## 快速上手

### 1. 构建

```bash
# 编译 aclnn 二进制（src/perf_*.cpp → build/bin/perf_*）
bash build.sh

# 编译 Direct Invoke 二进制（direct/<op>/ → direct/build/<op>/<op>_direct）
cd direct && bash build_direct.sh && cd ..
```

### 2. 评测单算子

```bash
# 自定义 vs 官方对比
bash run_unified.sh silu 65536 --impl both

# 仅评测官方
bash run_unified.sh silu 65536 --impl official

# 仅评测 Direct Invoke 自定义
bash run_unified.sh silu 65536 --impl custom

# 全部已编译算子
bash run_unified.sh all --impl both
```

输出：`reports/compare_<op>_<timestamp>.md`、`reports/unified_<op>_<impl>_<timestamp>.md`

### 3. 评测外部 vendor 算子（多模型批量）

外部项目（如 `cannbot_test_claude_deepseek_silu`）必须先编译出 vendor `.run` 包。

```bash
# 默认假设外部项目与本仓库平级
export EXT_PROJECTS_ROOT=/path/to/parent_dir   # 含 cannbot_test_claude_*/ 的目录
bash eval/eval_models.sh deepseek-v4-pro
```

输出：`eval/results/<model>/<op>/shape_*.json`，然后：

```bash
python3 eval/generate_report.py
# 输出: eval/eval_<timestamp>.md
```

## 架构

```
                   ┌─────────────────────────────────────┐
                   │ Layer 4: 综合判定 (framework/common/) │
                   │  - theoretical_time.py              │
                   │  - parse_summary.py                 │
                   │  - judge.py                         │
                   │  - credibility.py                   │
                   │  - unified_report.py                │
                   └─────────────────────────────────────┘
                                  ▲
                                  │
                   ┌─────────────────────────────────────┐
                   │ Layer 3: 可信性验证                  │
                   │  - golden_cpu.h (CPU FP32 ref)      │
                   │  - verify.h (L2 比对)               │
                   │  - REVERSE_KERNEL_GUIDE.md          │
                   └─────────────────────────────────────┘
                                  ▲
                                  │
                   ┌─────────────────────────────────────┐
                   │ Layer 2: 性能采集（官方 msprof）       │
                   │  - msprof op --warm-up=10           │
                   │  - .claude/skills/ops-profiling/    │
                   │      scripts/perf_summary.py        │
                   └─────────────────────────────────────┘
                                  ▲
                                  │
                   ┌─────────────────────────────────────┐
                   │ Layer 1: 算子二进制                  │
                   │  - aclnn 路径: build/bin/perf_*     │
                   │    （src/perf_*.cpp 编译）           │
                   │  - Direct Invoke: direct/build/...  │
                   │    （direct/<op>/op_host/ 编译）    │
                   └─────────────────────────────────────┘
```

## 目录结构

```
.
├── README.md                       # 本文件
├── CLAUDE.md                       # 给 Claude Code 用户的项目说明
├── CMakeLists.txt                  # aclnn perf 二进制构建
├── build.sh                        # 顶层构建脚本
├── run_unified.sh                  # 主入口：单算子评测
├── create_vendors.sh               # vendor 安装/卸载工具
│
├── .claude/                        # 官方 CANNBot skills (引用标准，不修改)
│   └── skills/ops-profiling/       # 性能采集工作流
│
├── asc-devkit/                     # 官方算子示例占位
│
├── include/perf_common.h           # aclnn 测试公共头
├── src/                            # aclnn API 测试源码
│   ├── perf_silu.cpp
│   ├── perf_gelu.cpp
│   ├── perf_layer_norm.cpp
│   ├── perf_matmul.cpp
│   ├── perf_batch_norm.cpp
│   ├── perf_matmul_softmax.cpp
│   └── verify_accuracy.cpp
│
├── configs/                        # shape 配置
│   ├── silu.json   ├── gelu.json
│   ├── layer_norm.json   ├── matmul.json
│   └── batch_norm.json   └── matmul_softmax.json
│
├── direct/                         # Direct Invoke 测试（adv_api 算子）
│   ├── build_direct.sh
│   ├── silu/   {op_host/, op_kernel/, CMakeLists.txt}
│   ├── layernorm/
│   └── matmul/
│
├── framework/                      # 我们的增量（可信性 + 判定）
│   ├── common/
│   │   ├── golden_cpu.h           # FP32 reference (silu/gelu/relu/matmul/layernorm)
│   │   ├── verify.h               # L2 误差比对
│   │   ├── run_msprof.sh          # msprof + perf_summary.py 薄包装
│   │   ├── parse_summary.py       # summary.txt → JSON
│   │   ├── theoretical_time.py    # 理论耗时计算
│   │   ├── judge.py               # 性能档位 + 瓶颈分类
│   │   ├── credibility.py         # 可信度评级
│   │   └── unified_report.py      # 综合报告生成
│   └── templates/
│       ├── REVERSE_KERNEL_GUIDE.md
│       └── direct_invoke_template.asc.tmpl
│
├── operators/                      # 性能数据归档（运行时生成）
│   └── <op>/docs/perf/round_NNN/   # msprof 8 CSV + summary.txt
│
├── reports/                        # 报告输出（运行时生成，含 2 个示例）
│   ├── unified_silu_official_*.md  # 单算子单实现示例
│   └── compare_silu_*.md           # 官方 vs 自定义对比示例
│
└── eval/                           # 跨模型批量评测
    ├── eval_models.sh
    ├── generate_report.py
    └── results/                    # 35 个 demo 数据点（含 deepseek/glm）
```

## 各组件接口

### `framework/common/` Python 模块

```python
# 解析 msprof summary.txt → JSON dict
from parse_summary import parse
data = parse("operators/silu/docs/perf/round_001/summary.txt")
# data 包含 task_duration_us / vec_ratio / mte2_ratio / l2_total_hit_rate / ...

# 计算理论耗时
from theoretical_time import estimate
theo = estimate("elementwise", {"n": 65536}, "fp16")
# theo = {"theoretical_us": 0.15, "bound_type": "memory", ...}

# 性能档位 + 瓶颈分类
from judge import judge
verdict = judge(data, theo)
# verdict = {"performance_grade": "...", "primary_bottleneck": "VEC",
#            "suggestions": [...], "warnings": [...]}

# 可信度评级
from credibility import grade
g = grade(vendor_ok=True, golden_ok=True, reverse_ok=True, msprof_ok=True)
# g = {"grade": "...", "level": 2, "reason": "三层验证全通过"}
```

### `framework/common/` Shell 工具

```bash
# 采集 + 归档（薄包装）
bash framework/common/run_msprof.sh <op_name> <binary> [args...]

# 带 tag 区分 custom/official
ROUND_TAG=custom bash framework/common/run_msprof.sh silu ./build/bin/perf_silu 1024 -t custom
```

### aclnn 二进制 CLI

```bash
./build/bin/perf_<op> <shape_args> [-t custom|official|both] [-i N] [-w M] [-l <vendor_lib>]
```

字段:
- `-t`: 实现选择（默认 official）
- `-i`: iter 次数（默认 100）
- `-w`: warmup 次数（默认 10）
- `-l`: custom 路径，指定 vendor `libcust_opapi.so`

### Direct Invoke 二进制 CLI

```bash
./direct/build/<op>/<op>_direct <shape_args> [-i N] [-w M] [--mode raw|tpipe|verify|all]
```

## 与官方做法的关系

本框架**不重复发明**官方已有的能力：
- 性能采集 → 用 `msprof op` + `perf_summary.py`
- 瓶颈分类 → 用 `.claude/skills/ops-profiling/SKILL.md` 的规则
- 8 CSV 字段 → 用 `references/csv_fields_reference.md`
- 优化速查 → 用 `references/optimization_quickref.md`

我们的**真正增量** = Layer 3（可信性验证）+ Layer 4（综合判定）。

## 数据可信度的重要性

一次评测的真实例子（见 `eval/eval_20260608_165203.md`）：

| 算子 | 表面"成绩" | 真实情况 |
|------|----------|---------|
| gelu | 快 11x | kernel 7/7 没执行 |
| layernorm | 快 170x | kernel 7/7 没执行 |
| silu | "慢 19000x" (1224ms) | 1224ms 是 launch 失败 host 重试常数 |

我们的 `kernel_verified` + `accuracy_verified` 检查识别出 27/35 数据不可信，避免了基于无效数据的优化决策。

## 输出格式

### aclnn 二进制单行 JSON

```json
{
  "op_name": "gelu", "shape": "67108864", "elems": 67108864,
  "avg_ms": 2.08, "min_ms": 2.05, "max_ms": 2.12, "first_call_ms": 2.30,
  "iters": 100, "warmup": 10, "gflops": 645.00,
  "kernel_verified": true, "accuracy_verified": true, "accuracy_l2_ratio": 0.0004,
  "op_type": "custom"
}
```

### 统一报告 markdown

`reports/unified_<op>_<timestamp>.md` 含 6 章节：总览 / 可信度分组 / 性能档位分组 / 瓶颈分布 / 各算子详细数据 / 数据可信度说明。

示例：`reports/unified_silu_official_20260608_155222.md`、`reports/compare_silu_20260608_155310.md`

## License

CANN-2.0（见 LICENSE，与 CANN 生态保持一致）
