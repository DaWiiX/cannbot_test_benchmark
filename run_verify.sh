#!/bin/bash
#
# run_verify.sh - 确定性验证 + 精度验证 + 性能统计
#
# 验证自定义 kernel 是否被正确调用，以及精度是否正常
#
# 用法:
#   bash run_verify.sh                    # 验证所有算子
#   bash run_verify.sh gelu               # 仅验证 gelu
#   bash run_verify.sh gelu,silu,matmul   # 指定多个算子
#

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

BUILD_DIR="$SCRIPT_DIR/build"
BIN="$BUILD_DIR/bin/verify_accuracy"
PERF_DIR="$BUILD_DIR/bin"
VENDOR_DIR="${ASCEND_HOME_PATH}/opp/vendors"
TMP_DIR="/tmp/verify_accuracy"
mkdir -p "$TMP_DIR"

# 默认测试配置
declare -A OP_SHAPES=(
    ["gelu"]="67108864"
    ["silu"]="67108864"
    ["matmul"]="1024,1024,1024"
)

declare -A VENDOR_NAMES=(
    ["gelu"]="gelu_custom"
    ["silu"]="silu_custom"
    ["matmul"]="matmul_custom"
)

declare -A PERF_FLOPS=(
    ["gelu"]="10"
    ["silu"]="8"
    ["matmul"]="0"  # matmul 用公式计算
)

# 解析参数
OPS_TO_TEST="${1:-gelu,silu,matmul}"
IFS=',' read -ra OPS <<< "$OPS_TO_TEST"

# 颜色输出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
NC='\033[0m'

log_info()  { echo -e "${CYAN}[INFO]${NC} $*"; }
log_ok()    { echo -e "${GREEN}[OK]${NC} $*"; }
log_warn()  { echo -e "${YELLOW}[WARN]${NC} $*"; }
log_err()   { echo -e "${RED}[ERROR]${NC} $*"; }
log_title() { echo -e "\n${CYAN}========================================${NC}"; echo -e "${CYAN} $*${NC}"; echo -e "${CYAN}========================================${NC}"; }

# 构建
if [ ! -f "$BIN" ]; then
    log_info "构建 verify_accuracy..."
    mkdir -p "$BUILD_DIR"
    cd "$BUILD_DIR"
    cmake "$SCRIPT_DIR" > /dev/null 2>&1
    make -j$(nproc) verify_accuracy > /dev/null 2>&1
    cd "$SCRIPT_DIR"
    log_ok "构建完成"
fi

# 检查二进制
if [ ! -f "$BIN" ]; then
    log_err "verify_accuracy 未找到，请检查构建"
    exit 1
fi

# Vendor 管理辅助函数
install_vendor() {
    local op=$1
    local vendor="${VENDOR_NAMES[$op]}"
    if [ -d "$VENDOR_DIR/$vendor" ]; then
        log_info "vendor $vendor 已安装"
        return 0
    fi
    log_info "安装 vendor: $vendor"
    bash "$SCRIPT_DIR/create_vendors.sh" install "$op" 2>&1 | tail -1
}

uninstall_vendor() {
    local op=$1
    local vendor="${VENDOR_NAMES[$op]}"
    if [ ! -d "$VENDOR_DIR/$vendor" ]; then
        return 0
    fi
    log_info "卸载 vendor: $vendor"
    rm -rf "$VENDOR_DIR/$vendor"
    log_ok "已卸载 $vendor"
}

# 结果汇总
declare -A RESULT_VERIFY
declare -A RESULT_PRECISION
declare -A RESULT_SPEEDUP

# ==========================================================
# 第一阶段：确定性验证 + 精度验证
# ==========================================================
log_title "第一阶段：确定性验证（确认自定义 kernel 被调用）"

for op in "${OPS[@]}"; do
    shape="${OP_SHAPES[$op]}"
    if [ -z "$shape" ]; then
        log_err "未知算子: $op"
        continue
    fi

    file_official="$TMP_DIR/${op}_official.bin"
    file_custom="$TMP_DIR/${op}_custom.bin"

    echo ""
    log_info "--- $op (shape=$shape) ---"

    # 1. 无 vendor → 保存官方输出
    uninstall_vendor "$op" 2>/dev/null
    log_info "运行官方 kernel（无 vendor）..."
    $BIN "$op" "$shape" "$file_official" save 2>&1 | grep -E "^(SAVE|ERROR)" || true

    # 2. 安装 vendor → 保存自定义输出
    install_vendor "$op"
    log_info "运行自定义 kernel（有 vendor）..."
    $BIN "$op" "$shape" "$file_custom" save 2>&1 | grep -E "^(SAVE|ERROR)" || true

    # 3. 对比
    log_info "对比输出..."
    COMPARE_OUT=$($BIN compare "$file_official" "$file_custom" 2>&1)
    echo "$COMPARE_OUT"

    # 解析结果
    differ=$(echo "$COMPARE_OUT" | grep "outputs_differ=" | sed 's/.*outputs_differ=//')
    l2=$(echo "$COMPARE_OUT" | grep "l2_relative_error=" | sed 's/.*l2_relative_error=//')
    prec=$(echo "$COMPARE_OUT" | grep "precision_ok=" | sed 's/.*precision_ok=//')

    if [ "$differ" = "YES" ]; then
        RESULT_VERIFY[$op]="✅ 自定义 kernel 已被调用（输出不同）"
    else
        RESULT_VERIFY[$op]="⚠️ 输出完全相同，kernel 可能未被替换"
    fi

    if [ "$prec" = "YES" ]; then
        RESULT_PRECISION[$op]="✅ 精度正常 (L2=$l2)"
    else
        RESULT_PRECISION[$op]="❌ 精度异常 (L2=$l2)"
    fi
done

# ==========================================================
# 第二阶段：卸载 vendor 后的清理
# ==========================================================
log_title "清理 vendor"
for op in "${OPS[@]}"; do
    uninstall_vendor "$op" 2>/dev/null
done

# ==========================================================
# 第三阶段：性能统计
# ==========================================================
log_title "第三阶段：性能统计（自定义 vs 官方）"

PERF_ITER=50
PERF_WARMUP=5

for op in "${OPS[@]}"; do
    shape="${OP_SHAPES[$op]}"
    perf_bin="$PERF_DIR/perf_$op"
    if [ ! -f "$perf_bin" ]; then
        log_warn "perf_$op 未找到，跳过性能测试"
        continue
    fi

    echo ""
    log_info "--- $op 性能测试 ---"

    # 无 vendor → 官方性能
    uninstall_vendor "$op" 2>/dev/null
    log_info "测试官方 kernel 性能..."
    # matmul 需要三个独立参数
    if [ "$op" = "matmul" ]; then
        IFS=',' read -ra SHAPE_ARGS <<< "$shape"
        OFFICIAL_OUT=$($perf_bin "${SHAPE_ARGS[@]}" -t official -i $PERF_ITER -w $PERF_WARMUP 2>&1)
    else
        OFFICIAL_OUT=$($perf_bin "$shape" -t official -i $PERF_ITER -w $PERF_WARMUP 2>&1)
    fi
    official_ms=$(echo "$OFFICIAL_OUT" | python3 -c "import sys,json; d=json.load(sys.stdin); print(d['avg_ms'])" 2>/dev/null || echo "")
    official_gflops=$(echo "$OFFICIAL_OUT" | python3 -c "import sys,json; d=json.load(sys.stdin); print(d['gflops'])" 2>/dev/null || echo "")
    official_kv=$(echo "$OFFICIAL_OUT" | python3 -c "import sys,json; d=json.load(sys.stdin); print(d['kernel_verified'])" 2>/dev/null || echo "")
    log_info "官方: avg=${official_ms}ms, GFLOPS=${official_gflops}, kernel_verified=${official_kv}"

    # 安装 vendor → 自定义性能
    install_vendor "$op"
    log_info "测试自定义 kernel 性能..."
    if [ "$op" = "matmul" ]; then
        IFS=',' read -ra SHAPE_ARGS <<< "$shape"
        CUSTOM_OUT=$($perf_bin "${SHAPE_ARGS[@]}" -t official -i $PERF_ITER -w $PERF_WARMUP 2>&1)
    else
        CUSTOM_OUT=$($perf_bin "$shape" -t official -i $PERF_ITER -w $PERF_WARMUP 2>&1)
    fi
    custom_ms=$(echo "$CUSTOM_OUT" | python3 -c "import sys,json; d=json.load(sys.stdin); print(d['avg_ms'])" 2>/dev/null || echo "")
    custom_gflops=$(echo "$CUSTOM_OUT" | python3 -c "import sys,json; d=json.load(sys.stdin); print(d['gflops'])" 2>/dev/null || echo "")
    custom_kv=$(echo "$CUSTOM_OUT" | python3 -c "import sys,json; d=json.load(sys.stdin); print(d['kernel_verified'])" 2>/dev/null || echo "")
    log_info "自定义: avg=${custom_ms}ms, GFLOPS=${custom_gflops}, kernel_verified=${custom_kv}"

    # 计算加速比
    if [ -n "$official_ms" ] && [ -n "$custom_ms" ]; then
        speedup=$(python3 -c "print(f'{$official_ms / $custom_ms:.2f}')" 2>/dev/null || echo "N/A")
        RESULT_SPEEDUP[$op]="官方=${official_ms}ms 自定义=${custom_ms}ms 加速比=${speedup}x"
    else
        RESULT_SPEEDUP[$op]="数据不完整"
    fi

    # 清理 vendor
    uninstall_vendor "$op" 2>/dev/null
done

# ==========================================================
# 汇总报告
# ==========================================================
log_title "验证报告汇总"

echo ""
printf "%-15s | %-40s | %-30s | %s\n" "算子" "确定性验证" "精度验证" "性能"
printf "%-15s-+-%-40s-+-%-30s-+-%s\n" "---------------" "----------------------------------------" "------------------------------" "-------------------"

for op in "${OPS[@]}"; do
    v="${RESULT_VERIFY[$op]:-未测试}"
    p="${RESULT_PRECISION[$op]:-未测试}"
    s="${RESULT_SPEEDUP[$op]:-未测试}"
    printf "%-15s | %-40s | %-30s | %s\n" "$op" "$v" "$p" "$s"
done

echo ""
log_info "临时文件保存在: $TMP_DIR"
log_info "如需清理: rm -rf $TMP_DIR"
