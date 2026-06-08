#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
judge.py — 性能达标判定器

综合实测数据（parse_summary 输出）+ 理论数据（theoretical_time 输出），
按官方 ops-profiling SKILL.md §4 给出性能等级、瓶颈分类、优化建议与额外 warnings。

主接口: judge(actual: dict, theoretical: dict) -> dict
"""

from __future__ import annotations

from typing import Dict, List, Tuple


# ---------------------------------------------------------------------------
# 优化建议库（照搬 .claude/skills/ops-profiling/references/optimization_quickref.md §1-4）
# ---------------------------------------------------------------------------
SUGGESTIONS: Dict[str, List[str]] = {
    "VEC": [
        "UB 融合：减少 GM 往返（优先级最高，预期 20-50% 提升）",
        "减少 Cast：检查 fp16/fp32 转换占比",
        "融合指令：合并 mul+add 等可融合序列",
    ],
    "MTE2": [
        "增大单次搬运量到 >=16KB",
        "512B 地址对齐（检查 fixpipe_ratio）",
        "L2 CacheMode：若 L2 hit rate <50% 启用",
        "DoubleBuffer：检查 InitBuffer 的 bufNum 是否设为 2",
        "增大 Tile 尺寸减少搬运次数",
    ],
    "CUBE": [
        "L0C 累加：减少多次矩阵乘法的搬运",
        "L1 数据复用：B 矩阵驻留 L1",
        "Matmul AtomicAdd 优化多核",
    ],
    "SCALAR": [
        "缩小 TilingData：减少不必要字段",
        "减少核数：数据量小时少核能减少头开销",
        "TPipe 外置：避免对象内创建",
    ],
    "BALANCED": [
        "增加 workspace 份数（从 2 增到 4）",
        "DoubleBuffer 使搬运和计算并行",
        "异步迭代：用 IterateAll/EnQueAll",
    ],
}


# ---------------------------------------------------------------------------
# 瓶颈分类（照搬 SKILL.md §4 + optimization_quickref §1-4 阈值规则）
# ---------------------------------------------------------------------------
def classify_bottleneck(actual: dict) -> Tuple[str, str]:
    """返回 (bottleneck_type, evidence_string)。"""
    ratios = {
        "VEC": actual.get("vec_ratio", 0) or 0,
        "MTE2": actual.get("mte2_ratio", 0) or 0,
        "CUBE": actual.get("cube_ratio", 0) or 0,
        "SCALAR": actual.get("scalar_ratio", 0) or 0,
    }

    max_type = max(ratios, key=ratios.get)
    max_val = ratios[max_type]

    if max_type == "VEC" and max_val > 0.50:
        return "VEC", f"vec_ratio={max_val * 100:.1f}% 是最高占比"
    if max_type == "MTE2" and max_val > 0.50:
        return "MTE2", f"mte2_ratio={max_val * 100:.1f}% 是最高占比"
    if max_type == "CUBE" and max_val > 0.40:
        return "CUBE", f"cube_ratio={max_val * 100:.1f}% 是最高占比"
    if max_type == "SCALAR" and max_val > 0.30:
        return "SCALAR", f"scalar_ratio={max_val * 100:.1f}% > 30%"

    return (
        "BALANCED",
        f"无主导单元（最高 {max_type}={max_val * 100:.1f}%），可能流水线气泡",
    )


# ---------------------------------------------------------------------------
# 额外 warnings 收集
# ---------------------------------------------------------------------------
def collect_warnings(actual: dict) -> List[str]:
    warnings: List[str] = []

    # 1. 头开销过大
    head_pct = actual.get("head_overhead_pct", 0) or 0
    if head_pct > 30:
        warnings.append(
            f"head_overhead {head_pct:.1f}% > 30%，数据量不足或核数过多"
        )

    # 2. Bank conflict
    cflt = actual.get("vec_total_cflt", 0) or 0
    if cflt > 0.15:
        warnings.append(f"vec_total_cflt {cflt * 100:.1f}% > 15% 严重")
    elif cflt > 0.05:
        warnings.append(f"vec_total_cflt {cflt * 100:.1f}% > 5% 需关注")

    # 3. L2 命中率低
    l2_hit = actual.get("l2_total_hit_rate", 1.0)
    if l2_hit is not None and l2_hit < 0.50:
        warnings.append(
            f"L2 命中率 {l2_hit * 100:.1f}% < 50%，考虑 CacheMode"
        )

    # 4. 频率降频（DVFS）
    cur_freq = actual.get("current_freq", 0) or 0
    rated_freq = actual.get("rated_freq", 0) or 0
    if cur_freq > 0 and rated_freq > 0 and cur_freq < rated_freq:
        warnings.append(
            f"DVFS 降频：Current {cur_freq} < Rated {rated_freq}"
        )

    # 5. ICache miss
    icache_miss = actual.get("icache_miss_rate", 0) or 0
    if icache_miss > 0.15:
        warnings.append(
            f"icache_miss {icache_miss * 100:.1f}% > 15%，代码量过大"
        )

    return warnings


# ---------------------------------------------------------------------------
# 主接口
# ---------------------------------------------------------------------------
def judge(actual: dict, theoretical: dict) -> dict:
    """综合实测 + 理论 → 性能等级 / 瓶颈 / 建议 / warnings。

    Args:
        actual: parse_summary.py 输出
        theoretical: theoretical_time.py 输出（必须含 theoretical_us）

    Returns:
        见模块 docstring 示例
    """
    actual_us = float(actual.get("task_duration_us", 0) or 0)
    theo_us = float(theoretical.get("theoretical_us", 0) or 0)

    if theo_us <= 0:
        gap_ratio = float("inf")
    else:
        gap_ratio = (actual_us - theo_us) / theo_us

    # 性能等级（SKILL.md §4.1）
    if gap_ratio < 0.20:
        grade = "✅"
        grade_text = "完全达标(<20%差距)"
    elif gap_ratio < 0.50:
        grade = "⚠️"
        grade_text = "有优化空间(20-50%)"
    else:
        grade = "❌"
        grade_text = "严重瓶颈(>50%)"

    bottleneck, evidence = classify_bottleneck(actual)
    suggestions = list(SUGGESTIONS.get(bottleneck, []))
    warnings = collect_warnings(actual)

    return {
        "performance_grade": grade,
        "performance_grade_text": grade_text,
        "actual_us": actual_us,
        "theoretical_us": theo_us,
        "gap_ratio": gap_ratio,
        "primary_bottleneck": bottleneck,
        "bottleneck_evidence": evidence,
        "suggestions": suggestions,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# 自测
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # case 1: silu 实际数据（4.12us）+ 理论（2.33us）
    actual_silu = {
        "task_duration_us": 4.12, "block_dim": 2,
        "vec_ratio": 0.553, "scalar_ratio": 0.073, "mte2_ratio": 0.230,
        "mte3_ratio": 0.182, "cube_ratio": 0,
        "vec_total_cflt": 0.025, "l2_total_hit_rate": 0.855,
        "head_overhead_pct": 0.0, "icache_miss_rate": 0.017,
        "current_freq": 1800, "rated_freq": 1800,
    }
    theo_silu = {"theoretical_us": 2.33, "bound_type": "memory"}
    r1 = judge(actual_silu, theo_silu)
    print("Case 1: silu 4.12us vs 2.33us theo")
    print(f"  grade: {r1['performance_grade']} {r1['performance_grade_text']}")
    print(f"  gap: {r1['gap_ratio'] * 100:.1f}%")
    print(f"  bottleneck: {r1['primary_bottleneck']} ({r1['bottleneck_evidence']})")
    print(f"  suggestions: {r1['suggestions'][0]}")
    print(f"  warnings: {r1['warnings']}")
    # 期望：gap=76.8% → ❌，bottleneck=VEC（vec_ratio=55.3%）

    # case 2: 完美达标
    actual_good = {**actual_silu, "task_duration_us": 2.5}
    r2 = judge(actual_good, theo_silu)
    print(f"\nCase 2: perfect (2.5us vs 2.33us): grade={r2['performance_grade']}")
    # 期望：gap=7.3% → ✅

    # case 3: SCALAR Bound（小数据头开销大）
    actual_scalar = {
        "task_duration_us": 30, "block_dim": 8,
        "vec_ratio": 0.10, "scalar_ratio": 0.45, "mte2_ratio": 0.10,
        "vec_total_cflt": 0, "l2_total_hit_rate": 0.95,
        "head_overhead_pct": 50, "current_freq": 1800, "rated_freq": 1800,
    }
    r3 = judge(actual_scalar, {"theoretical_us": 1.0, "bound_type": "compute"})
    print(f"\nCase 3: scalar bound (head_overhead=50%): bottleneck={r3['primary_bottleneck']}")
    print(f"  warnings: {r3['warnings']}")
    # 期望：SCALAR + head_overhead warning

    print("\nALL JUDGE CASES COMPLETED")
