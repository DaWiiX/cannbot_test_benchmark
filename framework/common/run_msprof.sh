#!/bin/bash
# ----------------------------------------------------------------------------------------------------------
# run_msprof.sh — msprof 总入口包装脚本
#
# 一键串联：msprof op 采集 -> perf_summary.py 归档 -> 输出关键摘要
#
# Usage:
#   bash framework/common/run_msprof.sh <op_name> <binary_path> [binary_args...]
#
# Example:
#   bash framework/common/run_msprof.sh silu direct/build/silu/silu_direct 1048576 --mode raw
# ----------------------------------------------------------------------------------------------------------
set -e

# ---------- 锚定项目根目录 ----------
SCRIPT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$SCRIPT_DIR"

# ---------- 参数校验 ----------
if [ "$#" -lt 2 ]; then
    cat <<EOF >&2
Usage: bash framework/common/run_msprof.sh <op_name> <binary_path> [binary_args...]

Example:
  bash framework/common/run_msprof.sh silu direct/build/silu/silu_direct 1048576 --mode raw

Arguments:
  <op_name>      Operator name (must match operators/<op_name>/ directory)
  <binary_path>  Path to the binary to profile (relative to project root or absolute)
  [args...]      Arguments forwarded to the binary
EOF
    exit 1
fi

OP_NAME="$1"
BINARY_PATH="$2"
shift 2
BINARY_ARGS=("$@")

# ---------- 可选 round 子标签（通过环境变量传入，避免与 binary 的 flag 冲突） ----------
# 用法示例：ROUND_TAG=official bash run_msprof.sh silu build/bin/perf_silu 65536
# 效果：归档目录命名为 round_NNN_official 而非 round_NNN
ROUND_TAG="${ROUND_TAG:-}"

OP_DIR="operators/${OP_NAME}"
TMP_DIR="/tmp/msprof_$$_${OP_NAME}"
PERF_SUMMARY_PY="${SCRIPT_DIR}/.claude/skills/ops-profiling/scripts/perf_summary.py"

# ---------- 清理函数 ----------
cleanup() {
    # 只清理本进程的临时目录
    rm -rf "$TMP_DIR" 2>/dev/null || true
}

# ---------- [STEP 1] 校验 operator 目录 ----------
echo "[STEP 1] 校验 operator 目录 ..."
if [ ! -d "$OP_DIR" ]; then
    echo "ERROR: operator 目录不存在: $OP_DIR" >&2
    echo "       请先在 operators/ 下创建对应算子目录。" >&2
    exit 2
fi

# ---------- [STEP 2] 校验 binary ----------
echo "[STEP 2] 校验 binary 路径 ..."
if [ ! -x "$BINARY_PATH" ]; then
    # 若是相对路径，再确认一次；不可执行也报错
    if [ ! -f "$BINARY_PATH" ]; then
        echo "ERROR: binary 不存在: $BINARY_PATH" >&2
        echo "       请先 build 该算子的可执行文件。" >&2
        exit 3
    fi
    echo "ERROR: binary 不可执行: $BINARY_PATH" >&2
    echo "       请检查执行权限：chmod +x $BINARY_PATH" >&2
    exit 3
fi

# ---------- [STEP 3] 校验 msprof 命令 ----------
echo "[STEP 3] 校验 msprof 命令 ..."
if ! command -v msprof >/dev/null 2>&1; then
    echo "ERROR: msprof 命令未找到。" >&2
    echo "       请加载 CANN 环境，例如：" >&2
    echo "         source /usr/local/Ascend/ascend-toolkit/set_env.sh" >&2
    echo "       或对应的 CANN 安装路径下的 set_env.sh。" >&2
    exit 4
fi

# ---------- [STEP 4] 校验 perf_summary.py ----------
echo "[STEP 4] 校验 perf_summary.py ..."
if [ ! -f "$PERF_SUMMARY_PY" ]; then
    echo "ERROR: perf_summary.py 不存在: $PERF_SUMMARY_PY" >&2
    echo "       请确认 .claude/skills/ops-profiling/ 已正确安装。" >&2
    exit 5
fi

# ---------- [STEP 5] 创建临时目录 ----------
# 注意：msprof 要求输出目录不能对 group/others 可写，必须 chmod 700
echo "[STEP 5] 创建临时目录: $TMP_DIR"
mkdir -p "$TMP_DIR"
chmod 700 "$TMP_DIR"
trap cleanup EXIT

# ---------- [STEP 6] 执行 msprof 采集 ----------
echo "[STEP 6] 执行 msprof op 采集 ..."
echo "         msprof op --warm-up=10 --launch-count=5 --output=$TMP_DIR $BINARY_PATH ${BINARY_ARGS[*]}"
if ! msprof op --warm-up=10 --launch-count=5 --output="$TMP_DIR" "$BINARY_PATH" "${BINARY_ARGS[@]}"; then
    echo "ERROR: msprof 采集失败。" >&2
    echo "       请检查 NPU 设备状态（npu-smi info）以及 binary 是否能独立运行。" >&2
    exit 6
fi

# ---------- [STEP 7] 定位 OPPROF 目录 ----------
echo "[STEP 7] 定位 OPPROF 输出目录 ..."
OPPROF_DIR="$(ls -td "$TMP_DIR"/OPPROF_* 2>/dev/null | head -1 || true)"
if [ -z "$OPPROF_DIR" ] || [ ! -d "$OPPROF_DIR" ]; then
    echo "ERROR: 未找到 OPPROF_* 输出目录，msprof 可能未生成数据。" >&2
    echo "       临时目录内容：" >&2
    ls -la "$TMP_DIR" >&2 || true
    exit 7
fi
echo "         OPPROF_DIR=$OPPROF_DIR"

# ---------- [STEP 7.5] 扁平化 CSV 文件 ----------
# msprof op 实际输出结构为 OPPROF_xxx/<kernel>/<launch_id>/<Metric>_<timestamp>.csv
# 而 perf_summary.py 期望扁平结构 OPPROF_xxx/<Metric>.csv
# 因此把各 launch 的同名 CSV 合并到 OPPROF 根目录（保留单份 header，追加所有数据行）
echo "[STEP 7.5] 扁平化 CSV 文件（合并多 launch 数据）..."
METRICS="PipeUtilization ArithmeticUtilization L2Cache Memory MemoryL0 MemoryUB OpBasicInfo ResourceConflictRatio"
for metric in $METRICS; do
    # 收集所有 launch 下该 metric 的 CSV
    csv_files=$(find "$OPPROF_DIR" -mindepth 2 -name "${metric}_*.csv" 2>/dev/null | sort)
    if [ -z "$csv_files" ]; then
        # 兼容已扁平的情况（不带时间戳）
        if [ -f "$OPPROF_DIR/${metric}.csv" ]; then
            continue
        fi
        echo "         WARN: 未找到 ${metric} CSV，跳过"
        continue
    fi
    out="$OPPROF_DIR/${metric}.csv"
    first=1
    for f in $csv_files; do
        if [ "$first" -eq 1 ]; then
            cat "$f" > "$out"
            first=0
        else
            # 跳过第一行 header，追加数据行
            tail -n +2 "$f" >> "$out"
        fi
    done
done

# 校验关键 CSV 已生成
if [ ! -f "$OPPROF_DIR/PipeUtilization.csv" ]; then
    echo "ERROR: 扁平化后未找到 PipeUtilization.csv，msprof 输出结构异常。" >&2
    echo "       OPPROF 目录内容：" >&2
    find "$OPPROF_DIR" -maxdepth 3 -type f -name "*.csv" >&2 || true
    exit 7
fi

# ---------- [STEP 8] 调用 perf_summary.py 归档 ----------
echo "[STEP 8] 归档到 $OP_DIR/docs/perf/ ..."
if [ -n "$ROUND_TAG" ]; then
    PERF_DIR="$OP_DIR/docs/perf"
    NEXT_NUM=$(ls -d "${PERF_DIR}"/round_* 2>/dev/null | sed 's/.*round_\([0-9]*\).*/\1/' | sort -n | tail -1)
    NEXT_NUM=${NEXT_NUM:-0}
    NEXT_NUM=$((NEXT_NUM + 1))
    ROUND_NAME=$(printf "round_%03d_%s" "$NEXT_NUM" "$ROUND_TAG")
    PYTHON_ARGS="--round-name $ROUND_NAME"
    echo "         round_tag=$ROUND_TAG -> $ROUND_NAME"
else
    PYTHON_ARGS=""
fi
if ! python3 "$PERF_SUMMARY_PY" "$OPPROF_DIR" "$OP_DIR" $PYTHON_ARGS; then
    echo "ERROR: perf_summary.py 归档失败。" >&2
    exit 8
fi

# ---------- [STEP 9] 定位 round 目录 ----------
echo "[STEP 9] 定位最新 round 目录 ..."
ROUND_DIR="$(ls -td "$OP_DIR"/docs/perf/round_* 2>/dev/null | head -1 || true)"
if [ -z "$ROUND_DIR" ] || [ ! -d "$ROUND_DIR" ]; then
    echo "ERROR: 未找到 round_* 目录，归档可能失败。" >&2
    exit 9
fi
SUMMARY_FILE="$ROUND_DIR/summary.txt"

# ---------- [STEP 10] 打印摘要 ----------
echo ""
echo "✓ msprof 采集完成"
if [ -n "$ROUND_TAG" ]; then
    echo "✓ round_tag: $ROUND_TAG"
fi
echo "✓ 归档目录: $ROUND_DIR/"
echo "✓ 摘要文件: $SUMMARY_FILE"
echo ""
echo "--- 关键指标 ---"
if [ -f "$SUMMARY_FILE" ]; then
    grep -E "Op:|Task Duration|aiv_time|vec_ratio%|mte2_ratio%|GM→UB|总命中" "$SUMMARY_FILE" | head -10 || true
else
    echo "(summary.txt 不存在)" >&2
fi

# trap EXIT 会自动清理临时目录
exit 0
