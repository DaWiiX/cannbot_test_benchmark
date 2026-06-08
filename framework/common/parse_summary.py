#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Parser for `operators/<op>/docs/perf/round_NNN/summary.txt`.

Converts the structured text produced by `perf_summary.py::generate_summary()`
into a flat JSON-compatible dict suitable for downstream judge.py automation.

Missing fields default to 0 (not None) to simplify arithmetic on the consumer
side. Percentage values are normalized to the 0-1 range.
"""

from __future__ import annotations

import re
from typing import Optional


# --------------------------------------------------------------------------- #
# Regex catalog
# --------------------------------------------------------------------------- #

# Header
_RE_OP = re.compile(
    r"Op:\s*(\S+)\s*\|\s*Type:\s*(\S+)\s*\|\s*Duration:\s*([\d.]+)us\s*\|"
    r"\s*BlockDim:\s*(\d+)\s*\|\s*Freq:\s*([\d.]+)/([\d.]+)"
)

# PipeUtilization section header — captures core count + prefix (aiv|aic)
_RE_PIPE_HEADER = re.compile(
    r"---\s*PipeUtilization\s*\((\d+)\s*cores,\s*prefix=(\w+)\)\s*---"
)

# Generic 3-column "name min avg max" table rows.
# We always extract `avg` (the middle value).
def _row_re(name_pattern: str) -> re.Pattern:
    return re.compile(
        rf"^\s*{name_pattern}\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)",
        re.MULTILINE,
    )

_RE_AIV_TIME = _row_re(r"aiv_time\(us\)")
_RE_AIC_TIME = _row_re(r"aic_time\(us\)")
_RE_VEC_RATIO = _row_re(r"vec_ratio%")
_RE_SCALAR_RATIO = _row_re(r"scalar_ratio%")
_RE_MTE2_RATIO = _row_re(r"mte2_ratio%")
_RE_MTE3_RATIO = _row_re(r"mte3_ratio%")
_RE_ICACHE_MISS = _row_re(r"icache_miss%")
_RE_CUBE_RATIO = _row_re(r"cube_ratio%")
_RE_FIXPIPE_RATIO = _row_re(r"fixpipe_ratio%")
_RE_MTE2_BW = _row_re(r"mte2_active_bw")
_RE_MTE3_BW = _row_re(r"mte3_active_bw")

# Memory
_RE_GM_UB = re.compile(
    r"GM→UB:\s*([\d.]+)KB total.*?BW usage:\s*([\d.]+)%"
)
_RE_UB_GM = re.compile(
    r"UB→GM:\s*([\d.]+)KB total.*?BW usage:\s*([\d.]+)%"
)
_RE_GM_UB_BW = re.compile(r"GM→UB avg BW:\s*([\d.]+)\s*GB/s")

# L2 cache
_RE_L2_TOTAL_HIT = re.compile(r"total_hit:\s*avg=([\d.]+)%")

# Resource conflict — single-line pipe-separated `name: x.xx%`
_RE_CFLT_KV = re.compile(r"(\w+_cflt):\s*([\d.]+)%")

# Head overhead
_RE_HEAD_OVERHEAD = re.compile(
    r"头开销:\s*([\d.]+)us\s*\(([\d.]+)%\)"
)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _avg(match: Optional[re.Match]) -> float:
    """Return the avg column (group 2) of a 3-col table row match, else 0."""
    if not match:
        return 0.0
    return float(match.group(2))


def _scan_avg(text: str, pattern: re.Pattern) -> float:
    m = pattern.search(text)
    return _avg(m) if m else 0.0


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #

def parse(summary_path: str) -> dict:
    """Parse a summary.txt produced by perf_summary.py into a flat dict.

    See module docstring for normalization rules.
    """
    with open(summary_path, "r", encoding="utf-8") as f:
        text = f.read()

    # --- Header ---
    op_name = "unknown"
    op_type = "unknown"
    task_duration_us = 0.0
    block_dim = 0
    current_freq = 0.0
    rated_freq = 0.0
    m = _RE_OP.search(text)
    if m:
        op_name = m.group(1)
        op_type = m.group(2)
        task_duration_us = float(m.group(3))
        block_dim = int(m.group(4))
        current_freq = float(m.group(5))
        rated_freq = float(m.group(6))

    # --- PipeUtilization header (core prefix detection) ---
    core_prefix = "aiv"
    m = _RE_PIPE_HEADER.search(text)
    if m:
        core_prefix = m.group(2)

    # --- Pipe metrics (avg column) ---
    # aiv/aic time
    aiv_time_us = _scan_avg(text, _RE_AIV_TIME if core_prefix == "aiv" else _RE_AIC_TIME)

    # ratios — table prints percentages, normalize to 0-1
    vec_ratio = _scan_avg(text, _RE_VEC_RATIO) / 100.0
    scalar_ratio = _scan_avg(text, _RE_SCALAR_RATIO) / 100.0
    mte2_ratio = _scan_avg(text, _RE_MTE2_RATIO) / 100.0
    mte3_ratio = _scan_avg(text, _RE_MTE3_RATIO) / 100.0
    icache_miss_rate = _scan_avg(text, _RE_ICACHE_MISS) / 100.0
    cube_ratio = _scan_avg(text, _RE_CUBE_RATIO) / 100.0
    fixpipe_ratio = _scan_avg(text, _RE_FIXPIPE_RATIO) / 100.0

    # bandwidths (GB/s) — table column is already raw GB/s
    mte2_active_bw_gbs = _scan_avg(text, _RE_MTE2_BW)
    mte3_active_bw_gbs = _scan_avg(text, _RE_MTE3_BW)

    # --- Memory section ---
    gm_to_ub_kb = 0.0
    gm_to_ub_bw_usage = 0.0
    m = _RE_GM_UB.search(text)
    if m:
        gm_to_ub_kb = float(m.group(1))
        gm_to_ub_bw_usage = float(m.group(2)) / 100.0

    ub_to_gm_kb = 0.0
    ub_to_gm_bw_usage = 0.0
    m = _RE_UB_GM.search(text)
    if m:
        ub_to_gm_kb = float(m.group(1))
        ub_to_gm_bw_usage = float(m.group(2)) / 100.0

    gm_to_ub_bw_gbs = 0.0
    m = _RE_GM_UB_BW.search(text)
    if m:
        gm_to_ub_bw_gbs = float(m.group(1))

    # --- L2 cache ---
    l2_total_hit_rate = 0.0
    m = _RE_L2_TOTAL_HIT.search(text)
    if m:
        l2_total_hit_rate = float(m.group(1)) / 100.0

    # --- Resource conflicts ---
    # The conflict line is a `|`-separated list; pick from a single scan.
    cflts: dict[str, float] = {}
    # Restrict the search to the ResourceConflict block to avoid stray matches
    rc_block = ""
    rc_idx = text.find("--- ResourceConflict ---")
    if rc_idx >= 0:
        # take up to next section break (blank-line + ---) or EOF
        end_idx = text.find("\n---", rc_idx + len("--- ResourceConflict ---"))
        rc_block = text[rc_idx:end_idx] if end_idx > 0 else text[rc_idx:]
    for km in _RE_CFLT_KV.finditer(rc_block):
        cflts[km.group(1)] = float(km.group(2)) / 100.0

    vec_total_cflt = cflts.get("vec_total_cflt", 0.0)
    bank_cflt = cflts.get("bank_cflt", 0.0)
    bankgroup_cflt = cflts.get("bankgroup_cflt", 0.0)

    # --- Head overhead ---
    head_overhead_us = 0.0
    head_overhead_pct = 0.0
    m = _RE_HEAD_OVERHEAD.search(text)
    if m:
        head_overhead_us = float(m.group(1))
        head_overhead_pct = float(m.group(2))

    return {
        "op_name": op_name,
        "op_type": op_type,
        "task_duration_us": task_duration_us,
        "block_dim": block_dim,
        "current_freq": current_freq,
        "rated_freq": rated_freq,
        "core_prefix": core_prefix,

        # Pipeline (avg, 0-1)
        "aiv_time_us": aiv_time_us,
        "vec_ratio": vec_ratio,
        "scalar_ratio": scalar_ratio,
        "mte2_ratio": mte2_ratio,
        "mte3_ratio": mte3_ratio,
        "icache_miss_rate": icache_miss_rate,
        "cube_ratio": cube_ratio,
        "fixpipe_ratio": fixpipe_ratio,

        # Bandwidth (avg, GB/s)
        "mte2_active_bw_gbs": mte2_active_bw_gbs,
        "mte3_active_bw_gbs": mte3_active_bw_gbs,
        "gm_to_ub_bw_gbs": gm_to_ub_bw_gbs,

        # Memory totals
        "gm_to_ub_kb": gm_to_ub_kb,
        "ub_to_gm_kb": ub_to_gm_kb,
        "gm_to_ub_bw_usage": gm_to_ub_bw_usage,
        "ub_to_gm_bw_usage": ub_to_gm_bw_usage,

        # L2 cache
        "l2_total_hit_rate": l2_total_hit_rate,

        # Resource conflicts (0-1)
        "vec_total_cflt": vec_total_cflt,
        "bank_cflt": bank_cflt,
        "bankgroup_cflt": bankgroup_cflt,

        # Head overhead
        "head_overhead_us": head_overhead_us,
        "head_overhead_pct": head_overhead_pct,

        # Provenance
        "summary_path": summary_path,
    }


# --------------------------------------------------------------------------- #
# Self-test / CLI
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    import sys
    import json

    if len(sys.argv) >= 2:
        result = parse(sys.argv[1])
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        import tempfile
        import os

        mock_summary = """=== 上板性能统计摘要 ===
Op: SiluKernel | Type: Silu | Duration: 48.10us | BlockDim: 8 | Freq: 1800/1800

--- PipeUtilization (8 cores, prefix=aiv) ---
                            min        avg        max
  aiv_time(us)              45.20      46.50      48.10
  vec_ratio%                12.50      15.30      18.20
  mte2_ratio%               45.00      47.20      49.50
  scalar_ratio%             2.10       2.80       3.50

--- Memory ---
  GM→UB: 4096.0KB total (512.0KB/core), BW usage: 82.50%

--- L2Cache ---
  total_hit: avg=85.5% (min=80.2%, max=88.7%)

--- ResourceConflict ---
  vec_total_cflt: 2.50% | bankgroup_cflt: 0.80% | bank_cflt: 1.20% | resc_cflt: 0.30% | mte_cflt: 0.20%

--- 头开销 ---
  Task Duration: 48.10us | 最长核: 48.10us | 头开销: 0.00us (0.0%)
"""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", delete=False, encoding="utf-8"
        ) as f:
            f.write(mock_summary)
            tmp = f.name

        try:
            result = parse(tmp)
            assert result["op_name"] == "SiluKernel", f"op_name: {result['op_name']}"
            assert result["task_duration_us"] == 48.10, f"duration: {result['task_duration_us']}"
            assert result["block_dim"] == 8, f"block_dim: {result['block_dim']}"
            assert abs(result["vec_ratio"] - 0.153) < 0.001, f"vec_ratio: {result['vec_ratio']}"
            assert abs(result["mte2_ratio"] - 0.472) < 0.001, f"mte2_ratio: {result['mte2_ratio']}"
            assert abs(result["l2_total_hit_rate"] - 0.855) < 0.001, f"l2: {result['l2_total_hit_rate']}"
            assert abs(result["vec_total_cflt"] - 0.025) < 0.001, f"vec_cflt: {result['vec_total_cflt']}"
            assert result["gm_to_ub_kb"] == 4096.0, f"gm_to_ub_kb: {result['gm_to_ub_kb']}"
            print("ALL PASS")
            print(json.dumps(result, indent=2, ensure_ascii=False))
        finally:
            os.unlink(tmp)
