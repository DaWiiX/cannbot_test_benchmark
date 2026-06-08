#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
credibility.py — 可信度评级器

输入 4 个布尔值（vendor_ok, golden_ok, reverse_ok, msprof_ok），
输出可信度评级和原因。

评级体系：
    ✅ (level=2) 完全可信
    ⚠️  (level=1) 基本可信
    ❌ (level=0) 不可信

纯 Python 3，无第三方依赖。
"""


def grade(vendor_ok: bool, golden_ok: bool, reverse_ok: bool, msprof_ok: bool) -> dict:
    """根据四个验证标志返回可信度评级。

    Args:
        vendor_ok:  vendor 路由是否有效
        golden_ok:  golden 验证是否通过
        reverse_ok: 反向验证是否通过
        msprof_ok:  msprof 硬件级数据是否可用

    Returns:
        dict: {"grade": "✅"|"⚠️"|"❌", "reason": "...", "level": 2|1|0}
    """
    # 规则 1：三层验证全通过 → ✅
    if golden_ok and reverse_ok and msprof_ok:
        return {"grade": "✅", "reason": "三层验证全通过", "level": 2}

    # 规则 5：无硬件级数据 → ❌
    if not msprof_ok:
        return {"grade": "❌", "reason": "无硬件级数据，仅有 wall-clock", "level": 0}

    # 规则 6：无任何验证且 vendor 也未生效 → ❌
    if (not golden_ok) and (not reverse_ok) and (not vendor_ok):
        return {"grade": "❌", "reason": "无任何验证，vendor 也未生效", "level": 0}

    # 规则 2：缺反向验证
    if golden_ok and msprof_ok and not reverse_ok:
        return {"grade": "⚠️", "reason": "缺反向验证", "level": 1}

    # 规则 3：缺 golden 验证
    if reverse_ok and msprof_ok and not golden_ok:
        return {"grade": "⚠️", "reason": "缺 golden 验证", "level": 1}

    # 规则 4：vendor 有效，部分验证通过
    if vendor_ok and (golden_ok or reverse_ok) and msprof_ok:
        return {"grade": "⚠️", "reason": "vendor 有效，部分验证通过", "level": 1}

    # 规则 7：兜底
    return {"grade": "⚠️", "reason": "部分验证通过", "level": 1}


if __name__ == "__main__":
    # 自测：4 种典型组合
    cases = [
        # (vendor_ok, golden_ok, reverse_ok, msprof_ok, expect_grade, desc)
        (True,  True,  True,  True,  "✅", "全 True → 完全可信"),
        (False, True,  True,  True,  "✅", "vendor_ok=False，其他 True（Direct Invoke 场景）"),
        (False, True,  False, True,  "⚠️", "golden_ok=True, msprof_ok=True，其余 False"),
        (True,  True,  True,  False, "❌", "msprof_ok=False → 无硬件级数据"),
    ]

    failed = 0
    for i, (v, g, r, m, expect, desc) in enumerate(cases, 1):
        result = grade(v, g, r, m)
        ok = result["grade"] == expect
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] case {i}: {desc}")
        print(f"        input:  vendor={v}, golden={g}, reverse={r}, msprof={m}")
        print(f"        expect: {expect}")
        print(f"        actual: {result}")
        if not ok:
            failed += 1

    print()
    if failed == 0:
        print("ALL PASS")
    else:
        print(f"{failed} CASE(S) FAILED")
        raise SystemExit(1)
