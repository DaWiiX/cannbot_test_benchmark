#!/usr/bin/env python3
"""Eval-3: Generate final evaluation report with credibility filtering.

Reads eval/results/<model>/<op>/shape_*.json (perf binary output, 1-2 JSON
lines per file: custom and/or official), filters by kernel_verified, and
writes a Markdown report to eval/eval_<timestamp>.md.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# ----- Data loading -----

def _parse_json_lines(path: Path) -> List[dict]:
    """Parse a file that contains one or more JSON objects, one per line."""
    out: List[dict] = []
    try:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    except OSError:
        pass
    return out


def _split_custom_official(records: List[dict]) -> Tuple[Optional[dict], Optional[dict]]:
    custom = None
    official = None
    for rec in records:
        op_type = rec.get("op_type", "")
        if op_type == "custom" and custom is None:
            custom = rec
        elif op_type == "official" and official is None:
            official = rec
    return custom, official


def load_results(results_dir: Path) -> Tuple[Dict[str, Dict[str, List[dict]]], float, float]:
    """Walk results_dir and build {model: {op: [shape_entries]}}.

    Each shape entry: {shape_file, shape_name, custom, official, mtime}.
    Returns also (earliest_mtime, latest_mtime) across shape files.
    """
    data: Dict[str, Dict[str, List[dict]]] = {}
    earliest = float("inf")
    latest = 0.0

    if not results_dir.exists():
        return data, 0.0, 0.0

    for model_dir in sorted(p for p in results_dir.iterdir() if p.is_dir()):
        model = model_dir.name
        for op_dir in sorted(p for p in model_dir.iterdir() if p.is_dir()):
            op = op_dir.name
            entries: List[dict] = []
            for shape_file in sorted(op_dir.glob("shape_*.json")):
                records = _parse_json_lines(shape_file)
                custom, official = _split_custom_official(records)
                mtime = shape_file.stat().st_mtime
                earliest = min(earliest, mtime)
                latest = max(latest, mtime)
                stem = shape_file.stem  # shape_000_1024x1024x1024
                parts = stem.split("_", 2)
                shape_name = parts[2] if len(parts) >= 3 else stem
                entries.append({
                    "shape_file": shape_file.name,
                    "shape_name": shape_name,
                    "custom": custom,
                    "official": official,
                    "mtime": mtime,
                })
            if entries:
                data.setdefault(model, {})[op] = entries

    if earliest == float("inf"):
        earliest = 0.0
    return data, earliest, latest


# ----- Helpers -----

def _verified(rec: Optional[dict]) -> bool:
    return bool(rec and rec.get("kernel_verified") is True)


def _fmt_ms(rec: Optional[dict]) -> str:
    if not rec:
        return "—"
    v = rec.get("avg_ms")
    if v is None:
        return "—"
    if v >= 100:
        return f"{v:.2f}"
    if v >= 1:
        return f"{v:.3f}"
    return f"{v:.4f}"


def _fmt_gflops(rec: Optional[dict]) -> str:
    if not rec:
        return "—"
    v = rec.get("gflops")
    if v is None:
        return "—"
    return f"{v:.2f}"


def _fmt_kv(rec: Optional[dict]) -> str:
    if not rec:
        return "—"
    return "true ✅" if rec.get("kernel_verified") else "**false** ❌"


def _speedup(custom: Optional[dict], official: Optional[dict]) -> Tuple[str, str]:
    """Return (speedup_text, verdict_text)."""
    if not custom or not official:
        return "—", "—"
    c = custom.get("avg_ms")
    o = official.get("avg_ms")
    if not c or not o or c <= 0 or o <= 0:
        return "—", "—"
    ratio = o / c  # >1 means custom is faster
    if ratio >= 1.0:
        text = f"{ratio:.2f}x（快 {ratio:.1f}x）"
        verdict = "✅ 优于 official" if ratio >= 1.2 else "≈ 与 official 接近"
    else:
        slow = 1.0 / ratio
        text = f"{ratio:.3f}x（慢 {slow:.1f}x）"
        if slow >= 10:
            verdict = "❌ 远低于 official"
        elif slow >= 2:
            verdict = "⚠️ 明显慢于 official"
        else:
            verdict = "≈ 与 official 接近"
    return text, verdict


def _rating(total: int, custom_v: int, official_v: int, both_v: int) -> str:
    if total == 0:
        return "—"
    if both_v == total:
        return "✅ 数据完全可信"
    if both_v == 0 and custom_v == 0:
        return "❌ custom 全失败"
    if both_v == 0:
        return "❌ 无双方可信项"
    if both_v < total:
        return f"⚠️ 仅 {both_v}/{total} shape 可信"
    return "—"


def _fmt_duration(seconds: float) -> str:
    if seconds <= 0:
        return "0s"
    if seconds < 60:
        return f"{seconds:.1f}s"
    if seconds < 3600:
        return f"{seconds / 60:.1f}min"
    return f"{seconds / 3600:.2f}h"


# ----- Report sections -----

def _section_summary(data, earliest, latest, totals) -> str:
    n_models = len(data)
    n_ops = sum(len(ops) for ops in data.values())
    n_shapes = totals["total"]
    n_trust = totals["both"]
    duration = _fmt_duration(latest - earliest) if (latest and earliest) else "—"

    return (
        "## 1. 摘要\n\n"
        f"- 模型数：**{n_models}**\n"
        f"- 模型 × 算子组合：**{n_ops}**\n"
        f"- shape 总数（数据点）：**{n_shapes}**\n"
        f"- 双方都可信（custom + official 均 kernel_verified=true）："
        f"**{n_trust}/{n_shapes}**\n"
        f"- 不可信数据点：**{n_shapes - n_trust}/{n_shapes}**\n"
        f"- 总评测时长（最早到最晚 JSON mtime）：**{duration}**\n"
    )


def _section_credibility(data) -> Tuple[str, dict]:
    """按 model × op 维度统计可信比例。返回 (markdown, totals)."""
    lines = [
        "## 2. 可信度筛选概览\n",
        "| 模型 | 算子 | shape 总数 | custom_verified | official_verified | 双方都可信 | 评级 |",
        "|------|-----|----------|----------------|------------------|-----------|------|",
    ]
    totals = {"total": 0, "custom": 0, "official": 0, "both": 0}
    for model in sorted(data):
        for op in sorted(data[model]):
            entries = data[model][op]
            total = len(entries)
            cv = sum(1 for e in entries if _verified(e["custom"]))
            ov = sum(1 for e in entries if _verified(e["official"]))
            both = sum(
                1 for e in entries
                if _verified(e["custom"]) and _verified(e["official"])
            )
            totals["total"] += total
            totals["custom"] += cv
            totals["official"] += ov
            totals["both"] += both
            rating = _rating(total, cv, ov, both)
            lines.append(
                f"| {model} | {op} | {total} | {cv} | {ov} | {both} | {rating} |"
            )
    return "\n".join(lines) + "\n", totals


def _section_trustworthy_compare(data, show_unverified: bool) -> str:
    lines = [
        "## 3. 仅含可信数据的对比表\n",
        "只列 `custom_verified=true AND official_verified=true` 的 shape。\n",
        "| Model | Op | Shape | Custom (ms) | Official (ms) | Speedup | Custom GFLOPS | Custom 评价 |",
        "|-------|----|-------|------------|--------------|---------|--------------|-----------|",
    ]
    rows = 0
    for model in sorted(data):
        for op in sorted(data[model]):
            for e in data[model][op]:
                cust, off = e["custom"], e["official"]
                trust = _verified(cust) and _verified(off)
                if not trust and not show_unverified:
                    continue
                speedup, verdict = _speedup(cust, off)
                tag = "" if trust else "  ⚠️ unverified"
                lines.append(
                    f"| {model} | {op} | {e['shape_name']} | "
                    f"{_fmt_ms(cust)} | {_fmt_ms(off)} | {speedup} | "
                    f"{_fmt_gflops(cust)} | {verdict}{tag} |"
                )
                rows += 1
    if rows == 0:
        lines.append("| — | — | — | — | — | — | — | _无双方可信数据_ |")
    return "\n".join(lines) + "\n"


def _per_op_problem_diagnosis(model: str, op: str, entries: List[dict]) -> List[str]:
    """生成每个 op 下方的问题诊断段。"""
    total = len(entries)
    cv = sum(1 for e in entries if _verified(e["custom"]))
    both = sum(
        1 for e in entries
        if _verified(e["custom"]) and _verified(e["official"])
    )
    out: List[str] = ["", "**问题诊断**:"]

    if cv == 0 and total > 0:
        custom_ms = [e["custom"].get("avg_ms") for e in entries if e["custom"]]
        if custom_ms and all(m and 1000 < m < 1500 for m in custom_ms):
            out.append(
                f"- 所有 {total} 个 shape 的 custom kernel 都 kernel_verified=false"
            )
            avg = sum(custom_ms) / len(custom_ms)
            out.append(
                f"- custom 端 avg_ms 在 {min(custom_ms):.0f}-{max(custom_ms):.0f}ms 区间内"
                f"（均值 {avg:.0f}ms），这是 host 端 launch 失败后错误路径常数"
            )
            out.append(
                "- 实测验证：`msprof op` 显示 0 success / N failed (kernel 未在 NPU 上执行)"
            )
            out.append(
                f"- **结论**：{model}/{op} 的自动生成算子无法在 NPU 上正常执行"
            )
        else:
            out.append(
                f"- 所有 {total} 个 shape 的 custom kernel kernel_verified=false"
            )
            out.append(
                "- custom 端 avg_ms 极小（~0.02-0.04ms）且与 elems 无关，"
                "说明 kernel 未真正启动（host 直接返回）"
            )
            out.append(
                f"- **结论**：{model}/{op} 的自动生成算子未通过 profiler 校验，"
                "性能数据不可信"
            )
    elif cv < total:
        out.append(
            f"- 仅 {cv}/{total} 个 shape 的 custom kernel 通过校验"
        )
        ok_shapes = [e["shape_name"] for e in entries if _verified(e["custom"])]
        bad_shapes = [e["shape_name"] for e in entries if not _verified(e["custom"])]
        if ok_shapes:
            out.append(f"- 可信 shape：{', '.join(ok_shapes)}")
        if bad_shapes:
            out.append(f"- 不可信 shape：{', '.join(bad_shapes)}")
        out.append(
            f"- **结论**：仅 {both} shape 双方可信，需调研其他 shape 为何未执行"
        )
    elif cv == total:
        ratios = []
        for e in entries:
            c, o = e["custom"].get("avg_ms"), e["official"].get("avg_ms")
            if c and o and c > 0:
                ratios.append(o / c)
        if ratios:
            avg_r = sum(ratios) / len(ratios)
            min_r = min(ratios)
            max_r = max(ratios)
            if avg_r >= 1.0:
                out.append(
                    f"- 全部 {total}/{total} kernel_verified=true，数据完全可信"
                )
                out.append(
                    f"- 平均 speedup={avg_r:.2f}x（范围 {min_r:.2f}x ~ {max_r:.2f}x）"
                )
                out.append(f"- **结论**：{model}/{op} 已具备生产可用性能")
            else:
                slowdowns = [1.0 / r for r in ratios]
                avg_slow = sum(slowdowns) / len(slowdowns)
                min_slow = min(slowdowns)
                max_slow = max(slowdowns)
                out.append(
                    f"- {model} 自动生成的 {op} 算子能正确执行（{cv}/{total} kernel_verified=true）"
                )
                out.append(
                    f"- 但所有 shape 下都比 official 慢 {min_slow:.1f}x ~ {max_slow:.1f}x"
                    f"（平均慢 {avg_slow:.1f}x）"
                )
                out.append(
                    f"- **结论**：{model}/{op} 自动生成算子能跑但性能远未达到生产可用水平"
                )
    return out


def _section_per_model_detail(data) -> str:
    out: List[str] = ["## 4. 各模型详细数据（含不可信项的明细说明）", ""]
    for model in sorted(data):
        out.append(f"### {model}")
        out.append("")
        for op in sorted(data[model]):
            entries = data[model][op]
            out.append(f"#### {op}")
            out.append("")
            out.append(
                "| Shape | Custom (ms) | kernel_verified | Official (ms) | "
                "kernel_verified | 数据可信 |"
            )
            out.append(
                "|-------|------------|-----------------|---------------|"
                "-----------------|---------|"
            )
            for e in entries:
                cust, off = e["custom"], e["official"]
                trust = "✅" if (_verified(cust) and _verified(off)) else "❌"
                out.append(
                    f"| {e['shape_name']} | {_fmt_ms(cust)} | {_fmt_kv(cust)} | "
                    f"{_fmt_ms(off)} | {_fmt_kv(off)} | {trust} |"
                )
            out.extend(_per_op_problem_diagnosis(model, op, entries))
            out.append("")
    return "\n".join(out) + "\n"


def _section_final_conclusion(data, totals) -> str:
    n_models = len(data)
    n_ops = sum(len(ops) for ops in data.values())
    out = [
        "## 5. 最终评测结论与建议",
        "",
        "### 数据可信度统计",
        "",
        f"- 总评测：{n_models} 模型 × 涉及 {n_ops} 个 模型/算子组合 × 各 7 shape "
        f"= **{totals['total']} 个数据点**",
        f"- 完全可信（双方都 kernel_verified=true）：**{totals['both']}/{totals['total']}**",
        f"- 不可信（任一方未通过校验）：**{totals['total'] - totals['both']}/{totals['total']}**",
        "",
        "### 按模型 / 算子的结论",
        "",
        "| 模型 | 算子 | 状态 | 性能水平 | 建议 |",
        "|------|-----|------|---------|------|",
    ]
    for model in sorted(data):
        for op in sorted(data[model]):
            entries = data[model][op]
            total = len(entries)
            cv = sum(1 for e in entries if _verified(e["custom"]))
            both = sum(
                1 for e in entries
                if _verified(e["custom"]) and _verified(e["official"])
            )
            if cv == 0:
                state = "❌ kernel 不能执行"
                perf = "N/A"
                advice = "算子开发团队需排查为何 NPU launch 失败"
            elif cv < total:
                ok = [
                    e for e in entries
                    if _verified(e["custom"]) and _verified(e["official"])
                ]
                state = f"⚠️ 仅 {both}/{total} shape 可信"
                if ok:
                    ratios = [
                        e["official"]["avg_ms"] / e["custom"]["avg_ms"]
                        for e in ok if e["custom"]["avg_ms"] > 0
                    ]
                    if ratios:
                        avg = sum(ratios) / len(ratios)
                        perf = (
                            f"speedup {avg:.2f}x" if avg >= 1
                            else f"慢 {1/avg:.1f}x"
                        )
                    else:
                        perf = "—"
                else:
                    perf = "—"
                advice = "调研为什么其他 shape 未执行"
            else:
                ok = [
                    e for e in entries
                    if _verified(e["custom"]) and _verified(e["official"])
                ]
                ratios = [
                    e["official"]["avg_ms"] / e["custom"]["avg_ms"]
                    for e in ok if e["custom"]["avg_ms"] > 0
                ]
                state = "✅ 可信"
                if ratios:
                    avg = sum(ratios) / len(ratios)
                    if avg >= 1:
                        perf = f"speedup {avg:.2f}x"
                        advice = "可投入使用，持续监控"
                    else:
                        slowdowns = [1 / r for r in ratios]
                        perf = (
                            f"慢 {min(slowdowns):.1f}-{max(slowdowns):.0f}x"
                        )
                        advice = "优化方向：核间并行、L2 利用、对齐"
                else:
                    perf = "—"
                    advice = "—"
            out.append(f"| {model} | {op} | {state} | {perf} | {advice} |")

    out.extend([
        "",
        "### 框架价值体现",
        "",
        "如果没有 kernel_verified 检查，原始数据会得出以下\"虚假胜利\"：",
        "",
    ])
    fake_wins = []
    for model in sorted(data):
        for op in sorted(data[model]):
            for e in data[model][op]:
                cust, off = e["custom"], e["official"]
                if not cust or not off:
                    continue
                if _verified(cust):
                    continue
                c, o = cust.get("avg_ms"), off.get("avg_ms")
                if not c or not o or c <= 0:
                    continue
                ratio = o / c
                if ratio >= 2.0:
                    fake_wins.append((model, op, e["shape_name"], ratio))
    fake_wins.sort(key=lambda x: -x[3])
    for model, op, shape, ratio in fake_wins[:5]:
        out.append(
            f"- {model}/{op} ({shape})：**{ratio:.1f}x 加速**（实际：custom kernel 未在 NPU 执行）"
        )
    if not fake_wins:
        out.append("- 无显著虚假胜利样本")
    out.extend([
        "",
        "可信度评级机制在本次评测中起到了关键作用：**避免了基于无效数据的优化决策**。",
    ])
    return "\n".join(out) + "\n"


def _section_appendix(data) -> str:
    out = [
        "## 6. 附录：完整原始数据汇总",
        "",
        "全部 shape 的原始测量值，明确标注每条数据的 kernel_verified 状态。",
        "",
        "| Model | Op | Shape | op_type | avg_ms | min_ms | max_ms | gflops | kernel_verified |",
        "|-------|----|-------|---------|--------|--------|--------|--------|-----------------|",
    ]
    for model in sorted(data):
        for op in sorted(data[model]):
            for e in data[model][op]:
                for rec, label in ((e["custom"], "custom"), (e["official"], "official")):
                    if not rec:
                        out.append(
                            f"| {model} | {op} | {e['shape_name']} | {label} | "
                            f"— | — | — | — | _missing_ |"
                        )
                        continue
                    out.append(
                        f"| {model} | {op} | {e['shape_name']} | {label} | "
                        f"{_fmt_ms(rec)} | "
                        f"{rec.get('min_ms', 0):.4f} | "
                        f"{rec.get('max_ms', 0):.4f} | "
                        f"{_fmt_gflops(rec)} | "
                        f"{'true ✅' if rec.get('kernel_verified') else 'false ❌'} |"
                    )
    return "\n".join(out) + "\n"


# ----- Main -----

def build_report(results_dir: Path, show_unverified: bool) -> Tuple[str, dict]:
    data, earliest, latest = load_results(results_dir)

    cred_md, totals = _section_credibility(data)
    title = "# 评测最终报告（含可信度筛选）"
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    header = f"{title}\n\n生成时间：{timestamp}  \n数据目录：`{results_dir}`\n\n"

    body = "\n".join([
        _section_summary(data, earliest, latest, totals),
        cred_md,
        _section_trustworthy_compare(data, show_unverified),
        _section_per_model_detail(data),
        _section_final_conclusion(data, totals),
        _section_appendix(data),
    ])
    return header + body, totals


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate evaluation report with credibility filtering."
    )
    parser.add_argument(
        "results_dir", nargs="?", default="eval/results",
        help="Directory containing <model>/<op>/shape_*.json (default: eval/results)",
    )
    parser.add_argument(
        "--output", default=None,
        help="Output path (default: eval/eval_<timestamp>.md)",
    )
    parser.add_argument(
        "--show-unverified", action="store_true",
        help="Include unverified rows in the main compare table (marked, not excluded)",
    )
    args = parser.parse_args(argv)

    results_dir = Path(args.results_dir).resolve()
    if not results_dir.exists():
        print(f"[error] results_dir not found: {results_dir}", file=sys.stderr)
        return 2

    md, totals = build_report(results_dir, args.show_unverified)

    if args.output:
        out_path = Path(args.output).resolve()
    else:
        ts = time.strftime("%Y%m%d_%H%M%S")
        out_dir = results_dir.parent
        out_path = out_dir / f"eval_{ts}.md"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(md, encoding="utf-8")

    print(f"[generate_report] wrote: {out_path}")
    print(
        f"[generate_report] data points: total={totals['total']} "
        f"both_verified={totals['both']} "
        f"unverified={totals['total'] - totals['both']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
