#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CANNBot 算子性能基准测试 - 统一编排脚本

两阶段测试策略：
  Phase 1 (custom): 安装 vendor → 自定义 kernel 在 NPU 上执行
  Phase 2 (official): 卸载 vendor → 官方 kernel 在 NPU 上执行

用法:
  python3 run_benchmark.py [--ops gelu,silu,...] [-i 100] [-w 10] [-o report.md] [--skip-missing]
"""

import os
import sys
import json
import shutil
import subprocess
import argparse
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Optional, Tuple

# ===================== 常量 =====================

BENCHMARK_DIR = Path(__file__).resolve().parent
PROJECTS_DIR = Path(os.environ.get("PROJECTS_DIR", Path(__file__).resolve().parent.parent))
BIN_DIR = BENCHMARK_DIR / "build" / "bin"
CONFIGS_DIR = BENCHMARK_DIR / "configs"
VENDOR_BASE = Path(os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest")) / "opp" / "vendors"

# op_name -> (vendor_name, project_path)
# vendor_name: 安装到 vendors/ 下的目录名
# project_path: 自定义算子项目根目录（包含 build/_CPack_Packages）
VENDOR_MAP = {
    "gelu": ("gelu_custom", PROJECTS_DIR / "cannbot_test_claude_deepseek_gelu/operators/gelu"),
    "silu": ("silu_custom", PROJECTS_DIR / "cannbot_test_claude_deepseek_silu/operators/silu"),
    "layer_norm": ("layer_norm_custom", PROJECTS_DIR / "cannbot_test_claude_glm_layernorm/operators/layer_norm"),
    "matmul": ("matmul_custom", PROJECTS_DIR / "cannbot_test_claude_deepseek_matmul/operators/matmul"),
    "batch_norm": ("batchnorm_custom", PROJECTS_DIR / "cannbot_test_claude_deepseek/operators/batchnorm"),
    "matmul_softmax": ("matmul_softmax_custom", PROJECTS_DIR / "cannbot_test_claude_deepseek/operators/matmul_softmax"),
}

# 算子配置：op_name -> config dict
OPERATOR_CONFIG = {
    "gelu": {
        "binary": "perf_gelu",
        "flops_per_element": 10,
        "build_args": lambda s: [",".join(str(d) for d in s["shape"])],
    },
    "silu": {
        "binary": "perf_silu",
        "flops_per_element": 8,
        "build_args": lambda s: [",".join(str(d) for d in s["shape"])],
    },
    "layer_norm": {
        "binary": "perf_layer_norm",
        "flops_per_element": 15,
        "build_args": lambda s: [
            ",".join(str(d) for d in s["input_shape"]),
            ",".join(str(d) for d in s["normalized_shape"]),
        ],
    },
    "matmul": {
        "binary": "perf_matmul",
        "flops_per_element": 2,
        "build_args": lambda s: [str(s["M"]), str(s["K"]), str(s["N"])],
        "shape_display": lambda s: f"M{s['M']}xK{s['K']}xN{s['N']}",
        "compute_gflops": lambda s, ms: (2.0 * s["M"] * s["N"] * s["K"] / 1e9) / (ms / 1e3) if ms > 0 else 0,
    },
    "batch_norm": {
        "binary": "perf_batch_norm",
        "flops_per_element": 12,
        "build_args": lambda s: [str(s["N"]), str(s["C"]), str(s["H"]), str(s["W"])],
        "shape_display": lambda s: f"{s['N']}x{s['C']}x{s['H']}x{s['W']}",
    },
    "matmul_softmax": {
        "binary": "perf_matmul_softmax",
        "flops_per_element": 2,
        "build_args": lambda s: [str(s["M"]), str(s["K"]), str(s["N"])],
        "shape_display": lambda s: f"M{s['M']}xK{s['K']}xN{s['N']}",
        "compute_gflops": lambda s, ms: ((2.0 * s["M"] * s["N"] * s["K"] + 3.0 * s["M"] * s["N"]) / 1e9) / (ms / 1e3) if ms > 0 else 0,
    },
}


# ===================== Vendor 管理 =====================

class VendorManager:
    """CANN 自定义算子 Vendor 注册管理器

    工作原理：
      - 安装：从 _CPack_Packages 复制完整 vendor 结构到 vendors/，写入 config.ini
      - 卸载：删除 vendor 目录，清空 config.ini
      - vendor 存在时：aclnnXxx 调用路由到自定义 kernel（NPU 实际执行）
      - vendor 不存在时：aclnnXxx 调用路由到官方 kernel（NPU 实际执行）
    """

    def __init__(self):
        self.vendor_base = VENDOR_BASE
        self.config_path = self.vendor_base / "config.ini"
        self._installed_vendors = []

    def install(self, op_names: List[str]) -> bool:
        """安装指定算子的 vendor"""
        vendor_names = []
        for op_name in op_names:
            if op_name not in VENDOR_MAP:
                print(f"  [WARN] 无 vendor 映射: {op_name}")
                continue

            vendor_name, project_path = VENDOR_MAP[op_name]
            pkg_vendor_dir = self._find_package_vendor_dir(project_path, vendor_name)

            if not pkg_vendor_dir:
                print(f"  [WARN] 未找到编译产物: {op_name} ({project_path})")
                continue

            vendor_dir = self.vendor_base / vendor_name

            # 删除旧目录（如果存在）
            if vendor_dir.exists():
                shutil.rmtree(vendor_dir)

            # 复制完整的 vendor 结构
            shutil.copytree(pkg_vendor_dir, vendor_dir)
            vendor_names.append(vendor_name)
            print(f"  [OK] 已安装 vendor: {vendor_name}")

        if not vendor_names:
            return False

        # 写入 config.ini
        self._write_config(vendor_names)
        self._installed_vendors = vendor_names
        return True

    def uninstall(self):
        """卸载所有已安装的 vendor"""
        # 删除 vendor 目录
        for vendor_name in self._installed_vendors:
            vendor_dir = self.vendor_base / vendor_name
            if vendor_dir.exists():
                shutil.rmtree(vendor_dir)
                print(f"  [OK] 已卸载 vendor: {vendor_name}")

        # 清空 config.ini
        if self.config_path.exists():
            self.config_path.unlink()
            print(f"  [OK] 已清除 config.ini")

        self._installed_vendors = []

    def uninstall_all(self):
        """卸载 vendors/ 下所有自定义算子"""
        if not self.vendor_base.exists():
            return

        for item in self.vendor_base.iterdir():
            if item.is_dir() and item.name != "config.ini":
                shutil.rmtree(item)
                print(f"  [OK] 已删除: {item.name}")

        if self.config_path.exists():
            self.config_path.unlink()

        print(f"  [OK] 已清除所有 vendor")

    def _find_package_vendor_dir(self, project_path: Path, vendor_name: str) -> Optional[Path]:
        """从项目的 _CPack_Packages 中查找 vendor 目录"""
        pkg_dir = (project_path / "build" / "_CPack_Packages" /
                   "Linux" / "External" / "custom_opp_ubuntu_aarch64.run" /
                   "packages" / "vendors" / vendor_name)
        if pkg_dir.exists():
            return pkg_dir
        return None

    def _write_config(self, vendor_names: List[str]):
        """写入 config.ini"""
        self.vendor_base.mkdir(parents=True, exist_ok=True)
        load_priority = ",".join(vendor_names)
        with open(self.config_path, 'w') as f:
            f.write(f"load_priority={load_priority}\n")


# ===================== 工具函数 =====================

def run_command(cmd: List[str], timeout: int = 300) -> Tuple[int, str, str]:
    """运行命令并返回结果"""
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return result.returncode, result.stdout, result.stderr
    except subprocess.TimeoutExpired:
        return -1, "", "Timeout"
    except Exception as e:
        return -1, "", str(e)


def parse_json_output(stdout: str) -> List[Dict]:
    """从二进制输出中解析所有 JSON 行"""
    results = []
    for line in stdout.strip().split('\n'):
        line = line.strip()
        if line.startswith('{') and line.endswith('}'):
            try:
                results.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return results


def load_config(op_name: str) -> Optional[Dict]:
    """加载算子配置文件"""
    config_path = CONFIGS_DIR / f"{op_name}.json"
    if not config_path.exists():
        return None
    with open(config_path, 'r', encoding='utf-8') as f:
        return json.load(f)


# ===================== 测试执行 =====================

class UnifiedBenchmarkRunner:
    """统一性能基准测试运行器 - 两阶段测试"""

    def __init__(self, iterations: int = 100, warmup: int = 10, skip_missing: bool = False):
        self.iterations = iterations
        self.warmup = warmup
        self.skip_missing = skip_missing

    def run_single(self, op_name: str, shape_entry: Dict, op_type: str) -> Optional[Dict]:
        """运行单个算子单个 shape 的单次测试

        通过 vendor 机制实现自定义/官方 kernel 切换：
          - vendor 安装时：-t official 路由到自定义 kernel
          - vendor 卸载时：-t official 路由到官方 kernel
        始终使用 -t official，通过 op_type 参数标记结果类别。

        Args:
            op_name: 算子名称
            shape_entry: shape 配置
            op_type: "custom" 或 "official"（仅标记结果，不影响调用路径）
        """
        op_cfg = OPERATOR_CONFIG.get(op_name)
        if not op_cfg:
            print(f"  [WARN] Unknown operator: {op_name}")
            return None

        binary = BIN_DIR / op_cfg["binary"]
        if not binary.exists():
            if self.skip_missing:
                return None
            print(f"  [WARN] Binary not found: {binary}")
            return None

        # 始终使用 -t official（链接的 API）
        # vendor 安装时，liboptiling.so 路由到自定义 kernel
        # vendor 卸载时，liboptiling.so 路由到官方 kernel
        shape_args = op_cfg["build_args"](shape_entry)
        cmd = [str(binary)] + shape_args + [
            "-t", "official",
            "-i", str(self.iterations),
            "-w", str(self.warmup),
        ]

        returncode, stdout, stderr = run_command(cmd, timeout=600)

        if returncode != 0:
            print(f"  [ERROR] Test failed (ret={returncode}): {' '.join(cmd)}")
            if stderr:
                print(f"    stderr: {stderr[:200]}")
            return None

        results = parse_json_output(stdout)

        # 打印 accuracy 信息（从 stderr 中提取）
        if stderr:
            for line in stderr.strip().split('\n'):
                if '[ACCURACY]' in line:
                    print(f"    {line.strip()}")

        if results:
            # 覆盖 op_type 为调用者期望的类别
            results[0]["op_type"] = op_type
            return results[0]

        return None

    def run_operator(self, op_name: str) -> List[Dict]:
        """运行单个算子的所有 shape 测试（两阶段）

        Phase 1: 安装 vendor → 运行 custom → 自定义 kernel
        Phase 2: 卸载 vendor → 运行 official → 官方 kernel
        """
        config = load_config(op_name)
        if not config:
            print(f"  [WARN] Config not found: {op_name}")
            return []

        print(f"\n{'='*60}")
        print(f"测试算子: {op_name}")
        print(f"{'='*60}")

        all_results = []
        shapes = config.get("test_shapes", [])

        # ===== Phase 1: Custom (vendor installed) =====
        print(f"\n  --- Phase 1: 自定义算子 (vendor 注册) ---")
        vendor_mgr = VendorManager()
        vendor_installed = vendor_mgr.install([op_name])

        if not vendor_installed:
            print(f"  [WARN] vendor 安装失败，跳过自定义测试")
        else:
            for shape_entry in shapes:
                desc = shape_entry.get("desc", "")
                shape_display = self._shape_display(op_name, shape_entry)
                print(f"  [{desc}] {shape_display} (custom) ... ", end="", flush=True)

                result = self.run_single(op_name, shape_entry, "custom")
                if result:
                    result["shape_desc"] = desc
                    all_results.append(result)
                    print(f"{result.get('avg_ms', 0):.4f}ms, "
                          f"{result.get('gflops', 0):.2f} GFLOPS")
                else:
                    print("失败")

        # ===== Phase 2: Official (vendor uninstalled) =====
        print(f"\n  --- Phase 2: 官方算子 (无 vendor) ---")
        vendor_mgr.uninstall()

        for shape_entry in shapes:
            desc = shape_entry.get("desc", "")
            shape_display = self._shape_display(op_name, shape_entry)
            print(f"  [{desc}] {shape_display} (official) ... ", end="", flush=True)

            result = self.run_single(op_name, shape_entry, "official")
            if result:
                result["shape_desc"] = desc
                all_results.append(result)
                print(f"{result.get('avg_ms', 0):.4f}ms, "
                      f"{result.get('gflops', 0):.2f} GFLOPS")
            else:
                print("失败")

        return all_results

    def _shape_display(self, op_name: str, shape_entry: Dict) -> str:
        """生成 shape 的显示字符串"""
        op_cfg = OPERATOR_CONFIG.get(op_name, {})
        display_fn = op_cfg.get("shape_display")
        if display_fn:
            return display_fn(shape_entry)

        if "shape" in shape_entry:
            return ",".join(str(d) for d in shape_entry["shape"])
        if "input_shape" in shape_entry:
            return ",".join(str(d) for d in shape_entry["input_shape"])
        return str(shape_entry)


# ===================== 报告生成 =====================

class ReportGenerator:
    """Markdown 报告生成器"""

    def generate(self, all_results: Dict[str, List[Dict]], output_path: str):
        """生成 Markdown 对比报告"""
        lines = []

        lines.append("# CANNBot 算子性能基准报告\n")
        lines.append(f"**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append(f"**测试环境**: Ascend 910B3, CANN 9.0.0, FP16")
        lines.append(f"**测试方法**: NPU 端 `aclrtEvent` 精确计时，"
                     f"预热{all_results.get('_warmup', 10)}次，"
                     f"测量{all_results.get('_iterations', 100)}次")
        lines.append(f"**对比方式**: 自定义算子 kernel（vendor 注册）vs 官方 CANN kernel（直接调用）")
        lines.append("\n---\n")

        # 各算子报告
        summary = []
        for op_name, results in all_results.items():
            if op_name.startswith('_'):
                continue
            if not results:
                continue
            op_summary = self._generate_operator_section(lines, op_name, results)
            if op_summary:
                summary.append(op_summary)

        # 汇总
        if summary:
            lines.append("## 汇总\n")
            lines.append("| 算子 | 测试Shape数 | 最佳比值 | 最差比值 | 平均比值 |")
            lines.append("|------|-----------|---------|---------|---------|")
            for s in summary:
                lines.append(f"| {s['op']} | {s['shapes']} | {s['best']:.2f} | {s['worst']:.2f} | {s['avg']:.2f} |")

            lines.append("\n### 比值说明\n")
            lines.append("- **比值 = 官方耗时 / 自定义耗时**")
            lines.append("- 比值 > 1.0 → 自定义算子更快")
            lines.append("- 比值 < 1.0 → 官方算子更快")
            lines.append("- 比值 = 1.0 → 性能相当")

        lines.append("\n---\n")
        lines.append("*报告由 CANNBot 性能基准测试框架自动生成*\n")

        # 写入
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines))

        print(f"\n[INFO] 报告已保存到: {output_path}")

    def _generate_operator_section(self, lines: List[str], op_name: str, results: List[Dict]) -> Optional[Dict]:
        """生成单个算子报告"""
        # 按 shape 分组
        shapes_data = {}
        for r in results:
            shape_key = r.get("shape", "unknown")
            desc = r.get("shape_desc", "")
            key = f"{shape_key} ({desc})" if desc else shape_key
            if key not in shapes_data:
                shapes_data[key] = {}
            shapes_data[key][r.get("op_type", "unknown")] = r

        lines.append(f"## {op_name}\n")
        lines.append("| Shape | 自定义 (ms) | 官方 (ms) | 比值 | 自定义 GFLOPS | 官方 GFLOPS |")
        lines.append("|-------|------------|-----------|------|--------------|-------------|")

        ratios = []

        for shape_key, types in shapes_data.items():
            custom = types.get("custom", {})
            official = types.get("official", {})

            custom_ms = f"{custom.get('avg_ms', 0):.4f}" if custom else "-"
            official_ms = f"{official.get('avg_ms', 0):.4f}" if official else "-"
            custom_gflops = f"{custom.get('gflops', 0):.2f}" if custom else "-"
            official_gflops = f"{official.get('gflops', 0):.2f}" if official else "-"

            ratio_str = "-"
            if custom and official:
                c_ms = custom.get("avg_ms", 0)
                o_ms = official.get("avg_ms", 0)
                if c_ms > 0:
                    ratio = o_ms / c_ms
                    ratios.append(ratio)
                    ratio_str = f"**{ratio:.2f}**"

            lines.append(f"| {shape_key} | {custom_ms} | {official_ms} | {ratio_str} | {custom_gflops} | {official_gflops} |")

        # 性能总结
        if ratios:
            lines.append("\n### 性能总结\n")
            best = max(ratios)
            worst = min(ratios)
            avg = sum(ratios) / len(ratios)
            lines.append(f"**自定义算子性能为官方的 {worst:.2f}x ~ {best:.2f}x，平均 {avg:.2f}x。**\n")

        lines.append("---\n")

        if ratios:
            return {
                "op": op_name,
                "shapes": len(shapes_data),
                "best": max(ratios),
                "worst": min(ratios),
                "avg": sum(ratios) / len(ratios),
            }
        return None


# ===================== 主函数 =====================

def main():
    parser = argparse.ArgumentParser(description='CANNBot 算子性能基准测试')
    parser.add_argument('--ops', '-o', type=str,
                        default='gelu,silu,layer_norm,matmul,batch_norm,matmul_softmax',
                        help='要测试的算子列表，逗号分隔 (默认: 全部)')
    parser.add_argument('--iterations', '-i', type=int, default=100,
                        help='测量迭代次数 (默认: 100)')
    parser.add_argument('--warmup', '-w', type=int, default=10,
                        help='预热次数 (默认: 10)')
    parser.add_argument('--output', type=str,
                        default=str(BENCHMARK_DIR / 'reports' / 'benchmark_report.md'),
                        help='报告输出路径')
    parser.add_argument('--skip-missing', action='store_true',
                        help='跳过缺失的二进制或配置')
    parser.add_argument('--clean-vendors', action='store_true',
                        help='仅清理 vendor 目录后退出')
    args = parser.parse_args()

    ops = [op.strip() for op in args.ops.split(',')]

    # 仅清理模式
    if args.clean_vendors:
        print("清理所有 vendor...")
        vm = VendorManager()
        vm.uninstall_all()
        return 0

    print("=" * 60)
    print("CANNBot 算子性能基准测试（两阶段：自定义 vs 官方）")
    print("=" * 60)
    print(f"算子: {', '.join(ops)}")
    print(f"迭代: {args.iterations}, 预热: {args.warmup}")
    print(f"二进制目录: {BIN_DIR}")
    print(f"测试策略: vendor 注册 → 自定义 kernel / 卸载 vendor → 官方 kernel")

    # 确保 vendor 目录干净
    vm = VendorManager()
    vm.uninstall_all()

    runner = UnifiedBenchmarkRunner(
        iterations=args.iterations,
        warmup=args.warmup,
        skip_missing=args.skip_missing,
    )

    all_results = {
        "_iterations": args.iterations,
        "_warmup": args.warmup,
    }

    for op_name in ops:
        results = runner.run_operator(op_name)
        all_results[op_name] = results

    # 最终清理 vendor
    vm.uninstall_all()

    # 生成报告
    report_gen = ReportGenerator()
    report_gen.generate(all_results, args.output)

    print("\n" + "=" * 60)
    print("测试完成！")
    print("=" * 60)

    return 0


if __name__ == '__main__':
    sys.exit(main())
