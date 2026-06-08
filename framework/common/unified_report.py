#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
unified_report.py — 多算子统一性能评测报告生成器

聚合多个算子的 summary.txt + 理论耗时 + 性能判定 + 可信度评级，
输出 Markdown 报告（6 个章节）。

接口（CLI）::

    python3 framework/common/unified_report.py \
        --ops silu,layernorm,matmul \
        --output reports/unified_<timestamp>.md
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from typing import Optional

# 同目录内 import（脚本/模块两种调用方式都支持）
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import parse_summary          # noqa: E402
import theoretical_time       # noqa: E402
import judge as judge_mod     # noqa: E402
import credibility            # noqa: E402


# --------------------------------------------------------------------------- #
# 配置：op 类型、shape、可信度推断
# --------------------------------------------------------------------------- #
OP_CONFIG = {
    "silu": {
        "op_type": "elementwise",
        "default_shape": {"n": 65536, "sub_op": "silu"},
        "shape_str": "65536",
        "dtype": "fp16",
        "test_path": "Direct Invoke (`direct/build/silu/silu_direct`)",
    },
    "layernorm": {
        "op_type": "layernorm",
        "default_shape": {"batch": 1024, "dim": 1024},
        "shape_str": "1024x1024",
        "dtype": "fp16",
        "test_path": "Direct Invoke (`direct/build/layernorm/layernorm_direct`)",
    },
    "matmul": {
        "op_type": "matmul",
        "default_shape": {"M": 64, "K": 64, "N": 64},
        "shape_str": "64x64x64",
        "dtype": "fp16",
        "test_path": "Direct Invoke (`direct/build/matmul/matmul_direct`)",
    },
}

# 实现类型标签（用于对比视图与未来的 perf JSON 解析）
# 注意：perf_*.cpp 的 JSON 输出里也有一个 "op_type" 字段，取值为 "custom"/"official"，
# 与本文件的 OP_CONFIG[*]["op_type"]（elementwise/matmul/...）语义冲突。
# 将来读 perf JSON 时，需要把那里的 "op_type" 映射成本文件的 `impl` 概念，
# 通过下表渲染人类可读标签。
IMPLEMENTATION_LABEL = {
    "official": "官方 aclnn API",
    "custom": "自定义 (vendor 路由 或 Direct Invoke)",
    "direct_invoke": "Direct Invoke (自定义)",
}

# adv_api 算子的 vendor 路由不会被识别，恒为 False
KNOWN_VENDOR_OK = {"silu": False, "layernorm": False, "matmul": False}
# Golden CPU FP32 比对在前期工作中已验证通过的算子
KNOWN_GOLDEN_OK = {"silu": True, "layernorm": True, "matmul": False}
# Reverse kernel 验证：silu/layernorm/matmul verify mode 都已工作
KNOWN_REVERSE_OK = {"silu": True, "layernorm": True, "matmul": True}


# --------------------------------------------------------------------------- #
# 单算子数据采集
# --------------------------------------------------------------------------- #
def collect_op(op: str, round_name: str, repo_root: str) -> dict:
    """收集单个算子的 actual / theoretical / judge / credibility。

    若 summary.txt 不存在，返回 status="missing" 的占位记录。
    """
    cfg = OP_CONFIG.get(op)
    if cfg is None:
        return {"op": op, "status": "unknown_op"}

    summary_path = os.path.join(
        repo_root, "operators", op, "docs", "perf", round_name, "summary.txt"
    )

    if not os.path.exists(summary_path):
        # 即便没采集，理论值仍可算出，给出"应当是什么"作为参考
        try:
            theo = theoretical_time.estimate(
                cfg["op_type"], cfg["default_shape"], cfg["dtype"]
            )
        except Exception as exc:  # pragma: no cover
            theo = {"theoretical_us": 0.0, "bound_type": "n/a",
                    "details": f"<estimate failed: {exc}>"}
        return {
            "op": op,
            "status": "missing",
            "summary_path": summary_path,
            "cfg": cfg,
            "theoretical": theo,
        }

    # 解析实测数据
    actual = parse_summary.parse(summary_path)
    # 算理论
    theo = theoretical_time.estimate(
        cfg["op_type"], cfg["default_shape"], cfg["dtype"]
    )
    # 综合判定
    judgement = judge_mod.judge(actual, theo)

    # 可信度
    cred = credibility.grade(
        vendor_ok=KNOWN_VENDOR_OK.get(op, False),
        golden_ok=KNOWN_GOLDEN_OK.get(op, False),
        reverse_ok=KNOWN_REVERSE_OK.get(op, False),
        msprof_ok=True,
    )

    return {
        "op": op,
        "status": "ok",
        "summary_path": summary_path,
        "cfg": cfg,
        "actual": actual,
        "theoretical": theo,
        "judgement": judgement,
        "credibility": cred,
        "round": round_name,
    }


# --------------------------------------------------------------------------- #
# 渲染辅助
# --------------------------------------------------------------------------- #
def _fmt_us(v) -> str:
    try:
        return f"{float(v):.2f}"
    except (TypeError, ValueError):
        return "N/A"


def _fmt_gap_pct(gap_ratio) -> str:
    try:
        gr = float(gap_ratio)
    except (TypeError, ValueError):
        return "N/A"
    if gr == float("inf"):
        return "inf"
    return f"{gr * 100:.0f}%"


def _fmt_pct(v) -> str:
    try:
        return f"{float(v) * 100:.1f}%"
    except (TypeError, ValueError):
        return "N/A"


# --------------------------------------------------------------------------- #
# Markdown 渲染
# --------------------------------------------------------------------------- #
def render_overview(records: list) -> str:
    lines = [
        "## 1. 总览",
        "",
        "| 算子 | 路径 | 实测 (us) | 理论 (us) | 差距 | 性能档位 | 可信度 | 主瓶颈 |",
        "|------|------|----------|----------|------|---------|--------|--------|",
    ]
    for rec in records:
        op = rec["op"]
        if rec["status"] != "ok":
            theo = rec.get("theoretical", {})
            theo_us = _fmt_us(theo.get("theoretical_us"))
            lines.append(
                f"| {op} | Direct Invoke | N/A | {theo_us} | N/A | 未采集 | N/A | N/A |"
            )
            continue
        cfg = rec["cfg"]
        j = rec["judgement"]
        cred = rec["credibility"]
        lines.append(
            f"| {op} | Direct Invoke | {_fmt_us(j['actual_us'])} | "
            f"{_fmt_us(j['theoretical_us'])} | {_fmt_gap_pct(j['gap_ratio'])} | "
            f"{j['performance_grade']} | {cred['grade']} | {j['primary_bottleneck']} |"
        )
    lines.append("")
    return "\n".join(lines)


def render_credibility_groups(records: list) -> str:
    groups = {"✅": [], "⚠️": [], "❌": []}
    missing = []
    for rec in records:
        if rec["status"] != "ok":
            missing.append(rec["op"])
            continue
        g = rec["credibility"]["grade"]
        reason = rec["credibility"]["reason"]
        groups.setdefault(g, []).append((rec["op"], reason))

    lines = ["## 2. 按可信度分组", ""]

    def _emit(title: str, key: str):
        items = groups.get(key, [])
        lines.append(f"### {title}（{len(items)} 个）")
        if not items:
            lines.append("- （空）")
        else:
            for op, reason in items:
                lines.append(f"- **{op}** — {reason}")
        lines.append("")

    _emit("✅ 完全可信", "✅")
    _emit("⚠️ 部分可信", "⚠️")
    _emit("❌ 不可信", "❌")

    lines.append(f"### 未采集（{len(missing)} 个）")
    if not missing:
        lines.append("- （空）")
    else:
        for op in missing:
            lines.append(f"- **{op}** — 未找到 summary.txt")
    lines.append("")
    return "\n".join(lines)


def render_perf_groups(records: list) -> str:
    """按 grade 分桶（✅ / ⚠️ / ❌），各组展开建议+warnings。"""
    buckets = {"✅": [], "⚠️": [], "❌": []}
    missing = []
    for rec in records:
        if rec["status"] != "ok":
            missing.append(rec["op"])
            continue
        g = rec["judgement"]["performance_grade"]
        buckets.setdefault(g, []).append(rec)

    lines = ["## 3. 按性能档位分组", ""]

    def _emit_bucket(title: str, key: str):
        recs = buckets.get(key, [])
        lines.append(f"### {title}（{len(recs)} 个）")
        if not recs:
            lines.append("- （空）")
            lines.append("")
            return
        for rec in recs:
            j = rec["judgement"]
            op = rec["op"]
            lines.append(
                f"- **{op}**: 实测 {_fmt_us(j['actual_us'])}us / "
                f"理论 {_fmt_us(j['theoretical_us'])}us "
                f"（差距 {_fmt_gap_pct(j['gap_ratio'])}）"
            )
            lines.append(
                f"  - 主瓶颈: {j['primary_bottleneck']} ({j['bottleneck_evidence']})"
            )
            sugs = j.get("suggestions", [])[:3]
            if sugs:
                lines.append("  - 优化建议 top 3:")
                for i, s in enumerate(sugs, 1):
                    lines.append(f"    {i}. {s}")
            warns = j.get("warnings", [])
            if warns:
                lines.append("  - Warnings:")
                for w in warns:
                    lines.append(f"    - {w}")
        lines.append("")

    _emit_bucket("✅ 完全达标（差距 <20%）", "✅")
    _emit_bucket("⚠️ 有优化空间（20-50%）", "⚠️")
    _emit_bucket("❌ 严重瓶颈（>50%）", "❌")

    lines.append(f"### 未采集（{len(missing)} 个）")
    if not missing:
        lines.append("- （空）")
    else:
        for op in missing:
            lines.append(f"- **{op}** — 数据未采集，无法判定性能")
    lines.append("")
    return "\n".join(lines)


def render_bottleneck_table(records: list) -> str:
    buckets = {"VEC": [], "MTE2": [], "CUBE": [], "SCALAR": [], "BALANCED": []}
    for rec in records:
        if rec["status"] != "ok":
            continue
        b = rec["judgement"]["primary_bottleneck"]
        buckets.setdefault(b, []).append(rec["op"])

    lines = [
        "## 4. 瓶颈分布",
        "",
        "| 瓶颈类型 | 算子数 | 算子列表 |",
        "|---------|--------|---------|",
    ]
    for b in ["VEC", "MTE2", "CUBE", "SCALAR", "BALANCED"]:
        ops = buckets.get(b, [])
        ops_str = ", ".join(ops) if ops else "—"
        lines.append(f"| {b} | {len(ops)} | {ops_str} |")
    lines.append("")
    return "\n".join(lines)


def render_op_detail(rec: dict) -> str:
    op = rec["op"]
    if rec["status"] != "ok":
        cfg = rec.get("cfg") or OP_CONFIG.get(op, {})
        theo = rec.get("theoretical", {})
        return (
            f"### {op}\n\n"
            f"**测试路径**: {cfg.get('test_path', 'N/A')}\n"
            f"**Shape**: {cfg.get('shape_str', 'N/A')} ({cfg.get('dtype', 'N/A').upper()})\n"
            f"**采集**: 未采集（{rec.get('summary_path', 'N/A')} 不存在）\n\n"
            f"| 指标 | 值 |\n|------|---|\n"
            f"| Task Duration | N/A |\n"
            f"| Block Dim | N/A |\n"
            f"| Frequency | N/A |\n"
            f"| 理论耗时 | {_fmt_us(theo.get('theoretical_us'))} us "
            f"({theo.get('bound_type', 'n/a')} bound) |\n"
            f"| 实际/理论差距 | N/A |\n\n"
            f"**可信度**: N/A（无 msprof 数据）\n"
            f"**瓶颈**: N/A\n"
            f"**说明**: 请先运行 msprof 采集本算子的 summary.txt\n"
        )

    cfg = rec["cfg"]
    actual = rec["actual"]
    theo = rec["theoretical"]
    j = rec["judgement"]
    cred = rec["credibility"]

    lines = [
        f"### {op}",
        "",
        f"**测试路径**: {cfg['test_path']}",
        f"**Shape**: {cfg['shape_str']} ({cfg['dtype'].upper()})",
        f"**采集**: msprof op --warm-up=10 --launch-count=5 ({rec['round']})",
        "",
        "| 指标 | 值 |",
        "|------|---|",
        f"| Task Duration | {_fmt_us(actual.get('task_duration_us'))} us |",
        f"| Block Dim | {actual.get('block_dim', 'N/A')} |",
        f"| Frequency | {actual.get('current_freq', 'N/A')}/"
        f"{actual.get('rated_freq', 'N/A')} MHz |",
        f"| 理论耗时 | {_fmt_us(theo.get('theoretical_us'))} us "
        f"({theo.get('bound_type', 'n/a')} bound) |",
        f"| 实际/理论差距 | {_fmt_gap_pct(j['gap_ratio'])} "
        f"({j['performance_grade']} {j['performance_grade_text']}) |",
        "",
        "| 流水线占比 | avg |",
        "|----|---|",
        f"| vec_ratio | {_fmt_pct(actual.get('vec_ratio'))} |",
        f"| mte2_ratio | {_fmt_pct(actual.get('mte2_ratio'))} |",
        f"| mte3_ratio | {_fmt_pct(actual.get('mte3_ratio'))} |",
        f"| scalar_ratio | {_fmt_pct(actual.get('scalar_ratio'))} |",
        f"| cube_ratio | {_fmt_pct(actual.get('cube_ratio'))} |",
        "",
        "| 资源 | avg |",
        "|----|---|",
        f"| GM→UB BW usage | {_fmt_pct(actual.get('gm_to_ub_bw_usage'))} |",
        f"| L2 hit rate | {_fmt_pct(actual.get('l2_total_hit_rate'))} |",
        f"| vec_total_cflt | {_fmt_pct(actual.get('vec_total_cflt'))} |",
        f"| head_overhead | {actual.get('head_overhead_pct', 0):.1f}% |",
        "",
        f"**可信度**: {cred['grade']} ({cred['reason']})",
        f"**瓶颈**: {j['primary_bottleneck']} ({j['bottleneck_evidence']})",
    ]

    sugs = j.get("suggestions", [])
    if sugs:
        lines.append("**优化建议**:")
        for i, s in enumerate(sugs[:3], 1):
            lines.append(f"{i}. {s}")
    else:
        lines.append("**优化建议**: （无）")

    warns = j.get("warnings", [])
    lines.append("")
    if warns:
        lines.append("**Warnings**:")
        for w in warns:
            lines.append(f"- {w}")
    else:
        lines.append("**Warnings**: （无）")
    lines.append("")
    return "\n".join(lines)


def render_op_details(records: list) -> str:
    lines = ["## 5. 各算子详细数据", ""]
    for rec in records:
        lines.append(render_op_detail(rec))
        lines.append("---")
        lines.append("")
    return "\n".join(lines)


def render_credibility_note() -> str:
    return (
        "## 6. 数据可信度说明\n"
        "\n"
        "本报告综合了四种数据源：\n"
        "1. **官方 msprof op** — Atlas A2/A3 硬件级 profiling (8 CSV)\n"
        "2. **官方 perf_summary.py** — CSV 解析与归档（`.claude/skills/ops-profiling/`）\n"
        "3. **CPU FP32 Golden** — `framework/common/golden_cpu.h`"
        "（silu/gelu/relu/matmul/layernorm）\n"
        "4. **Reverse Kernel 反向验证** — 确认 kernel 真实执行而非路由到官方\n"
        "\n"
        "判定规则照搬官方 `.claude/skills/ops-profiling/SKILL.md` §4 + "
        "`references/optimization_quickref.md`。\n"
    )


def render_header(records: list) -> str:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return (
        "# 统一算子性能评测报告\n"
        "\n"
        f"**生成时间**: {ts}\n"
        f"**算子数量**: {len(records)}\n"
        "**测试环境**: Atlas A2/A3, CANN 9.0.0\n"
        "\n"
        "---\n"
    )


def render_report(records: list) -> str:
    parts = [
        render_header(records),
        render_overview(records),
        "---\n",
        render_credibility_groups(records),
        "---\n",
        render_perf_groups(records),
        "---\n",
        render_bottleneck_table(records),
        "---\n",
        render_op_details(records),
        render_credibility_note(),
    ]
    return "\n".join(parts)


# --------------------------------------------------------------------------- #
# Compare mode：official vs custom（基于 round_NNN_<tag>/ 命名）
# --------------------------------------------------------------------------- #
import glob as _glob   # noqa: E402  # local to avoid disturbing existing imports


def find_latest_round(op_name: str, repo_root: str, tag: str = "") -> Optional[str]:
    """查找某算子下最新一轮 round 目录。

    Args:
        op_name: 算子名，如 "silu"
        repo_root: 仓库根路径
        tag: round 子标签。"official" / "custom" / "" 表示无标签（兼容旧目录）

    Returns:
        最新 round 目录的绝对路径，或 None（找不到时）

    示例:
        find_latest_round("silu", root, "official") → .../perf/round_005_official
        find_latest_round("silu", root, "")         → .../perf/round_005
    """
    perf_dir = os.path.join(repo_root, "operators", op_name, "docs", "perf")
    if not os.path.isdir(perf_dir):
        return None

    if tag:
        # 严格匹配 round_<NNN>_<tag>
        candidates = [
            p for p in _glob.glob(os.path.join(perf_dir, f"round_*_{tag}"))
            if os.path.isdir(p) and os.path.basename(p).endswith(f"_{tag}")
        ]
    else:
        # 严格无 tag：round_<NNN>（只允许 1 个下划线）
        candidates = [
            p for p in _glob.glob(os.path.join(perf_dir, "round_*"))
            if os.path.isdir(p) and os.path.basename(p).count("_") == 1
        ]

    if not candidates:
        return None
    # 按目录名排序（lexicographic 对 round_NNN_xxx 序号自然递增）
    candidates.sort(key=lambda p: os.path.basename(p))
    return candidates[-1]


def render_comparison_section(op_name: str, repo_root: str) -> str:
    """生成 'official vs custom' 对比章节（基于最新 round_NNN_official/custom 目录）。"""
    official_round = find_latest_round(op_name, repo_root, "official")
    custom_round = find_latest_round(op_name, repo_root, "custom")

    if not official_round or not custom_round:
        return (
            f"## {op_name} 对比\n\n"
            f"⚠️ 数据不全：official={official_round}, custom={custom_round}\n\n"
            f"请先用 ROUND_TAG=official / ROUND_TAG=custom 各跑一次 "
            f"`framework/common/run_msprof.sh` 采集数据。\n"
        )

    off_path = os.path.join(official_round, "summary.txt")
    cus_path = os.path.join(custom_round, "summary.txt")
    if not os.path.exists(off_path) or not os.path.exists(cus_path):
        return (
            f"## {op_name} 对比\n\n"
            f"⚠️ summary.txt 缺失：\n"
            f"- official: `{off_path}` exists={os.path.exists(off_path)}\n"
            f"- custom: `{cus_path}` exists={os.path.exists(cus_path)}\n"
        )

    off = parse_summary.parse(off_path)
    cus = parse_summary.parse(cus_path)

    off_us = float(off.get("task_duration_us", 0) or 0)
    cus_us = float(cus.get("task_duration_us", 0) or 0)
    if cus_us > 0:
        speedup = off_us / cus_us
        speedup_str = f"{speedup:.2f}x"
    else:
        speedup = float("inf")
        speedup_str = "inf"

    # 结论行
    # speedup = off_us / cus_us
    #   > 1 ⇒ 官方耗时更长 ⇒ 自定义更快
    #   < 1 ⇒ 官方耗时更短 ⇒ 官方更快
    if speedup == float("inf"):
        verdict = "自定义算子耗时为 0，无法比较"
    elif speedup > 1.0:
        verdict = f"自定义算子快 {speedup:.2f}x"
    elif speedup < 1.0:
        verdict = f"官方算子快 {1.0 / speedup:.2f}x"
    else:
        verdict = "性能完全相同"

    if speedup == float("inf") or abs(speedup - 1.0) > 0.1:
        tip = "建议优化方向：见各自单算子详细数据章节"
    else:
        tip = "性能相当"

    lines = [
        f"## {op_name} — 官方 vs 自定义对比",
        "",
        f"- 官方实现: {IMPLEMENTATION_LABEL['official']}",
        f"- 自定义实现: {IMPLEMENTATION_LABEL['custom']}",
        "",
        "| 指标 | 官方 (aclnn) | 自定义 (Direct Invoke) | 比值 (官方/自定义) |",
        "|------|--------------|------------------------|-------------------|",
        f"| Task Duration | {off_us:.2f} us | {cus_us:.2f} us | {speedup_str} |",
        f"| Block Dim | {off.get('block_dim', 'N/A')} | {cus.get('block_dim', 'N/A')} | — |",
        f"| vec_ratio | {_fmt_pct(off.get('vec_ratio'))} | {_fmt_pct(cus.get('vec_ratio'))} | — |",
        f"| mte2_ratio | {_fmt_pct(off.get('mte2_ratio'))} | {_fmt_pct(cus.get('mte2_ratio'))} | — |",
        f"| mte3_ratio | {_fmt_pct(off.get('mte3_ratio'))} | {_fmt_pct(cus.get('mte3_ratio'))} | — |",
        f"| L2 hit rate | {_fmt_pct(off.get('l2_total_hit_rate'))} | {_fmt_pct(cus.get('l2_total_hit_rate'))} | — |",
        f"| vec_total_cflt | {_fmt_pct(off.get('vec_total_cflt'))} | {_fmt_pct(cus.get('vec_total_cflt'))} | — |",
        "",
        "**结论**:",
        f"- {verdict}",
        f"- {tip}",
        "",
        "**数据来源**:",
        f"- 官方: `{off_path}`",
        f"- 自定义: `{cus_path}`",
        "",
    ]
    return "\n".join(lines)


def render_compare_report(ops: list, repo_root: str) -> str:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    parts = [
        "# 官方 vs 自定义 性能对比报告\n",
        f"**生成时间**: {ts}\n",
        f"**算子数量**: {len(ops)}\n",
        "**测试环境**: Atlas A2/A3, CANN 9.0.0\n",
        "\n---\n",
    ]
    for op in ops:
        parts.append(render_comparison_section(op, repo_root))
        parts.append("---\n")
    return "\n".join(parts)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _resolve_repo_root(start: str) -> str:
    """从脚本路径向上找到包含 operators/ 的仓库根。"""
    d = start
    for _ in range(6):
        if os.path.isdir(os.path.join(d, "operators")):
            return d
        d = os.path.dirname(d)
    # 兜底：CWD
    return os.getcwd()


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description="统一算子性能评测报告生成器")
    parser.add_argument("--ops", required=True,
                        help="逗号分隔，如 silu,layernorm,matmul")
    parser.add_argument("--output", default=None,
                        help="输出路径，默认 reports/unified_<timestamp>.md")
    parser.add_argument("--round", default="round_001",
                        help="读哪一轮数据，默认 round_001")
    parser.add_argument("--compare", action="store_true",
                        help="对比 official vs custom，要求 operators/<op>/docs/perf/"
                             "round_NNN_official/ 和 round_NNN_custom/ 都存在")
    args = parser.parse_args(argv)

    repo_root = _resolve_repo_root(_HERE)
    ops = [o.strip() for o in args.ops.split(",") if o.strip()]
    if not ops:
        print("ERROR: --ops 解析为空", file=sys.stderr)
        return 2

    if args.compare:
        text = render_compare_report(ops, repo_root)
        output_path = args.output
        if output_path is None:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = os.path.join(repo_root, "reports",
                                       f"compare_{ts}.md")
        os.makedirs(os.path.dirname(os.path.abspath(output_path)) or ".",
                    exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"[unified_report] (compare) wrote {output_path}")
        return 0

    records = [collect_op(op, args.round, repo_root) for op in ops]

    output_path = args.output
    if output_path is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join(repo_root, "reports", f"unified_{ts}.md")

    os.makedirs(os.path.dirname(os.path.abspath(output_path)) or ".",
                exist_ok=True)

    text = render_report(records)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(text)

    # CLI 摘要（写到 stderr，不污染 stdout 上的可能管道用途）
    ok_ops = [r["op"] for r in records if r["status"] == "ok"]
    missing_ops = [r["op"] for r in records if r["status"] != "ok"]
    print(f"[unified_report] wrote {output_path}")
    print(f"[unified_report] ok={ok_ops}  missing={missing_ops}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
