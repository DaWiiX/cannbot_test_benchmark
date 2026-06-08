#!/bin/bash
# ----------------------------------------------------------------------------------------------------------
# run_unified.sh — 一键编排脚本（任务 D.1 + E.1）
#
# 串联：检查二进制 -> msprof 采集 -> 生成统一报告 -> 输出摘要
#
# Usage:
#   bash run_unified.sh <op_name> [shape_args...] [--impl official|custom|both]
#   bash run_unified.sh all [--impl official|custom|both]
#
# Examples:
#   bash run_unified.sh silu 65536 --mode raw                  # 默认 --impl custom（Direct Invoke）
#   bash run_unified.sh silu 65536 --impl official             # 跑官方 aclnn API 实现
#   bash run_unified.sh silu 65536 --impl custom               # 跑自定义 Direct Invoke
#   bash run_unified.sh silu 65536 --impl both                 # 两者都跑 + 生成对比报告
#   bash run_unified.sh layernorm "1024,1024" "1024" --mode raw
#   bash run_unified.sh matmul 64 64 64 --impl both
#   bash run_unified.sh all                                    # 跑所有 custom 算子
#   bash run_unified.sh all --impl official                    # 跑所有 official 算子
# ----------------------------------------------------------------------------------------------------------
set -e

# ---------- 锚定项目根目录 ----------
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

# ---------- 颜色定义 ----------
C_RESET='\033[0m'
C_RED='\033[1;31m'
C_GRN='\033[1;32m'
C_YLW='\033[1;33m'
C_BLU='\033[1;34m'
C_CYN='\033[1;36m'

step() {
    echo -e "\n${C_BLU}========== $* ==========${C_RESET}"
}

info() {
    echo -e "${C_CYN}[INFO]${C_RESET} $*"
}

ok() {
    echo -e "${C_GRN}[OK]${C_RESET} $*"
}

warn() {
    echo -e "${C_YLW}[WARN]${C_RESET} $*"
}

err() {
    echo -e "${C_RED}[ERR]${C_RESET} $*" >&2
}

# ---------- usage ----------
usage() {
    cat <<EOF
Usage:
  bash run_unified.sh <op_name> [shape_args...] [--impl official|custom|both]
  bash run_unified.sh all [--impl official|custom|both]

--impl 取值（默认 custom）:
  custom    跑 direct/build/<op>/<op>_direct （Direct Invoke 自动生成算子）
  official  跑 build/bin/perf_<op>           （官方 aclnn API 实现）
  both      先 official 再 custom，最后生成对比报告（reports/compare_<op>_*.md）

Examples:
  bash run_unified.sh silu 65536 --mode raw              # 默认 custom
  bash run_unified.sh silu 65536 --impl official
  bash run_unified.sh silu 65536 --impl both
  bash run_unified.sh layernorm "1024,1024" "1024" --mode raw
  bash run_unified.sh matmul 64 64 64 --impl both
  bash run_unified.sh all                                # 全量 custom
  bash run_unified.sh all --impl official                # 全量 official

Already-compiled custom (direct) operators:
EOF
    if ls direct/build/*/*_direct 2>/dev/null | head -1 >/dev/null 2>&1; then
        ls direct/build/*/*_direct 2>/dev/null | xargs -n1 basename 2>/dev/null | sed 's/_direct$//' | sed 's/^/  - /'
    else
        echo "  (none — run: cd direct && bash build_direct.sh)"
    fi
    echo ""
    echo "Already-compiled official (aclnn) operators:"
    if ls build/bin/perf_* 2>/dev/null | head -1 >/dev/null 2>&1; then
        ls build/bin/perf_* 2>/dev/null | xargs -n1 basename 2>/dev/null | sed 's/^perf_//' | sed 's/^/  - /'
    else
        echo "  (none — run: bash build.sh)"
    fi
}

# ---------- default shape 分发 ----------
# 给定 op 名，echo 出对应的 binary 参数（不含 binary 路径本身，不含 -t/-i/-w 等 impl 参数）
default_args_for() {
    local op="$1"
    case "$op" in
        silu)
            echo "65536"
            ;;
        layernorm|layer_norm)
            echo "1024,1024 1024"
            ;;
        matmul)
            echo "64 64 64"
            ;;
        gelu)
            echo "65536"
            ;;
        batch_norm)
            echo "1024,1024"
            ;;
        matmul_softmax)
            echo "64 64 64"
            ;;
        *)
            return 1
            ;;
    esac
}

# ---------- 根据 op + impl 解析二进制路径 ----------
# stdout: 二进制相对路径
# return: 0 找到，1 未找到
resolve_binary() {
    local op="$1"
    local impl="$2"
    case "$impl" in
        custom)
            echo "direct/build/${op}/${op}_direct"
            ;;
        official)
            # layernorm 在 build/bin/ 下叫 perf_layer_norm
            local op_bin="$op"
            if [ "$op" = "layernorm" ]; then
                op_bin="layer_norm"
            fi
            echo "build/bin/perf_${op_bin}"
            ;;
        *)
            return 1
            ;;
    esac
}

# ---------- 跑单个算子（不生成报告，仅采集）----------
# 用法: run_one_op_collect <op> <impl> <shape_args...>
run_one_op_collect() {
    local op="$1"
    local impl="$2"
    shift 2

    local binary
    binary="$(resolve_binary "$op" "$impl")"
    if [ -z "$binary" ]; then
        err "未知 impl: $impl"
        return 1
    fi

    # STEP 1: 检查二进制
    step "STEP 1 [${op}/${impl}] 检查二进制"
    if [ ! -x "$binary" ]; then
        err "二进制不存在或不可执行: $binary"
        if [ "$impl" = "custom" ]; then
            err "请先执行: cd direct && bash build_direct.sh"
        else
            err "请先执行: bash build.sh"
        fi
        return 1
    fi
    ok "二进制就绪: $binary"

    # 构造 binary 参数：custom 沿用原参数；official 追加 -t official -i 10 -w 3
    local -a bin_args=()
    if [ "$impl" = "official" ]; then
        bin_args=("$@" -t official -i 10 -w 3)
    else
        bin_args=("$@")
    fi

    # STEP 2: 调用 run_msprof.sh 采集（带 ROUND_TAG）
    step "STEP 2 [${op}/${impl}] msprof 采集"
    info "命令: ROUND_TAG=${impl} bash framework/common/run_msprof.sh ${op} ${binary} ${bin_args[*]}"
    if ! ROUND_TAG="$impl" bash framework/common/run_msprof.sh "$op" "$binary" "${bin_args[@]}"; then
        err "msprof 采集失败 (op=${op}, impl=${impl})"
        return 1
    fi
    ok "msprof 采集完成: ${op}/${impl}"
    return 0
}

# ---------- 生成报告并输出摘要 ----------
# 用法: generate_report <ops_csv> <tag> [--compare]
generate_report() {
    local ops_csv="$1"
    local tag="$2"
    local extra_flag="${3:-}"

    local ts
    ts="$(date +%Y%m%d_%H%M%S)"
    local out
    if [ "$extra_flag" = "--compare" ]; then
        out="reports/compare_${tag}_${ts}.md"
    else
        out="reports/unified_${tag}_${ts}.md"
    fi

    mkdir -p reports

    step "STEP 3 [${tag}] 生成统一报告"
    if [ "$extra_flag" = "--compare" ]; then
        info "命令: python3 framework/common/unified_report.py --ops ${ops_csv} --compare --output ${out}"
        if ! python3 framework/common/unified_report.py --ops "$ops_csv" --compare --output "$out"; then
            err "对比报告生成失败"
            return 1
        fi
    else
        info "命令: python3 framework/common/unified_report.py --ops ${ops_csv} --output ${out}"
        if ! python3 framework/common/unified_report.py --ops "$ops_csv" --output "$out"; then
            err "报告生成失败"
            return 1
        fi
    fi
    ok "报告已生成: $out"

    # STEP 4: 输出摘要
    step "STEP 4 [${tag}] 关键摘要"
    if [ -f "$out" ]; then
        echo -e "${C_CYN}---- 报告前 30 行 ----${C_RESET}"
        head -30 "$out"
        echo -e "${C_CYN}----------------------${C_RESET}"
        echo ""
        echo -e "${C_GRN}完整报告见:${C_RESET} $out"
    else
        warn "报告文件未找到: $out"
    fi
}

# ---------- 参数解析：先把 --impl X 从位置参数里抽出来 ----------
# 输入：原始 "$@"
# 输出：全局 IMPL 变量 + 剩余 POSITIONAL 数组
IMPL="custom"
POSITIONAL=()
while [ "$#" -gt 0 ]; do
    case "$1" in
        --impl)
            if [ -z "${2:-}" ]; then
                err "--impl 需要参数（official|custom|both）"
                exit 1
            fi
            IMPL="$2"
            shift 2
            ;;
        --impl=*)
            IMPL="${1#--impl=}"
            shift
            ;;
        *)
            POSITIONAL+=("$1")
            shift
            ;;
    esac
done

# 校验 IMPL
case "$IMPL" in
    custom|official|both) ;;
    *)
        err "--impl 取值非法: ${IMPL}（应为 official|custom|both）"
        exit 1
        ;;
esac

# 重置位置参数
set -- "${POSITIONAL[@]}"

# ---------- 主流程 ----------
if [ "$#" -lt 1 ]; then
    usage
    exit 0
fi

MODE_OR_OP="$1"
shift || true

# -------------------- both 模式：递归调用 self 两次 + 生成对比报告 --------------------
if [ "$IMPL" = "both" ]; then
    if [ "$MODE_OR_OP" = "all" ]; then
        # all + both: 对每个 op 都跑 official + custom 并生成对比报告
        step "全量 both 模式: 枚举 official+custom 都有的算子"
        OPS_LIST=()
        for bin in direct/build/*/*_direct; do
            [ -x "$bin" ] || continue
            op_name="$(basename "$bin" | sed 's/_direct$//')"
            # 检查 official 二进制是否也存在
            off_bin="$(resolve_binary "$op_name" official)"
            if [ -x "$off_bin" ]; then
                OPS_LIST+=("$op_name")
            else
                warn "算子 ${op_name} 缺少 official 二进制 ($off_bin)，跳过"
            fi
        done
        if [ "${#OPS_LIST[@]}" -eq 0 ]; then
            err "未发现同时有 custom + official 的算子"
            exit 1
        fi
        info "将对算子 [${OPS_LIST[*]}] 做 both 对比"
        for op in "${OPS_LIST[@]}"; do
            default_shape="$(default_args_for "$op" || true)"
            if [ -z "$default_shape" ]; then
                warn "${op} 无 default shape，跳过"
                continue
            fi
            # shellcheck disable=SC2086
            bash "$0" "$op" $default_shape --impl both || warn "${op} both 失败"
        done
        exit 0
    fi

    OP="$MODE_OR_OP"
    info "both 模式: op=${OP}, args=$*"

    # 校验两个二进制都存在
    custom_bin="$(resolve_binary "$OP" custom)"
    official_bin="$(resolve_binary "$OP" official)"
    if [ ! -x "$custom_bin" ]; then
        err "custom 二进制不存在: $custom_bin（cd direct && bash build_direct.sh）"
        exit 1
    fi
    if [ ! -x "$official_bin" ]; then
        err "official 二进制不存在: $official_bin（bash build.sh）"
        exit 1
    fi

    # 如果没传 shape 用 default
    if [ "$#" -eq 0 ]; then
        if default_shape="$(default_args_for "$OP")"; then
            warn "未指定 shape，使用 default: ${default_shape}"
            # shellcheck disable=SC2086
            set -- $default_shape
        else
            err "算子 ${OP} 未配置 default shape，请显式传入 shape 参数"
            exit 1
        fi
    fi

    step "BOTH 模式 [1/2]: 先跑 official"
    bash "$0" "$OP" "$@" --impl official
    step "BOTH 模式 [2/2]: 再跑 custom"
    bash "$0" "$OP" "$@" --impl custom

    step "BOTH 模式: 生成对比报告"
    ts="$(date +%Y%m%d_%H%M%S)"
    out="reports/compare_${OP}_${ts}.md"
    mkdir -p reports
    info "命令: python3 framework/common/unified_report.py --ops ${OP} --compare --output ${out}"
    if ! python3 framework/common/unified_report.py --ops "$OP" --compare --output "$out"; then
        err "对比报告生成失败"
        exit 1
    fi
    ok "对比报告已生成: $out"
    echo -e "\n${C_CYN}---- 对比报告前 40 行 ----${C_RESET}"
    head -40 "$out"
    echo -e "${C_CYN}--------------------------${C_RESET}"
    echo ""
    echo -e "${C_GRN}完整对比报告见:${C_RESET} $out"
    exit 0
fi

# -------------------- 非 both 模式 --------------------
if [ "$MODE_OR_OP" = "all" ]; then
    # ==================== 全量模式 ====================
    step "全量模式 [impl=${IMPL}]: 枚举已编译算子"
    OPS_LIST=()
    if [ "$IMPL" = "custom" ]; then
        for bin in direct/build/*/*_direct; do
            [ -x "$bin" ] || continue
            op_name="$(basename "$bin" | sed 's/_direct$//')"
            OPS_LIST+=("$op_name")
        done
    else
        # official
        for bin in build/bin/perf_*; do
            [ -x "$bin" ] || continue
            op_name="$(basename "$bin" | sed 's/^perf_//')"
            # 把 layer_norm 归一化为 layernorm，让 default_args_for / round 目录命名一致
            if [ "$op_name" = "layer_norm" ]; then
                op_name="layernorm"
            fi
            OPS_LIST+=("$op_name")
        done
    fi

    if [ "${#OPS_LIST[@]}" -eq 0 ]; then
        err "未发现任何已编译算子（impl=${IMPL}）"
        if [ "$IMPL" = "custom" ]; then
            err "请先执行: cd direct && bash build_direct.sh"
        else
            err "请先执行: bash build.sh"
        fi
        exit 1
    fi

    info "发现已编译算子: ${OPS_LIST[*]}"

    SUCCESS_OPS=()
    FAILED_OPS=()
    for op in "${OPS_LIST[@]}"; do
        if ! default_shape="$(default_args_for "$op")"; then
            warn "算子 ${op} 未配置 default shape，跳过"
            FAILED_OPS+=("${op}(no-default-shape)")
            continue
        fi
        # custom 默认追加 --mode raw（保持向后兼容）；official 不需要
        if [ "$IMPL" = "custom" ]; then
            default_shape="${default_shape} --mode raw"
        fi
        info "运行 ${op}（default shape: ${default_shape}）"
        # shellcheck disable=SC2086
        if run_one_op_collect "$op" "$IMPL" $default_shape; then
            SUCCESS_OPS+=("$op")
        else
            FAILED_OPS+=("$op")
        fi
    done

    if [ "${#SUCCESS_OPS[@]}" -eq 0 ]; then
        err "所有算子采集均失败，跳过报告生成"
        exit 1
    fi

    OPS_CSV="$(IFS=, ; echo "${SUCCESS_OPS[*]}")"
    info "采集成功算子: ${OPS_CSV}"
    if [ "${#FAILED_OPS[@]}" -gt 0 ]; then
        warn "采集失败/跳过: ${FAILED_OPS[*]}"
    fi

    generate_report "$OPS_CSV" "all_${IMPL}"

else
    # ==================== 单算子模式 ====================
    OP="$MODE_OR_OP"
    info "单算子模式: op=${OP}, impl=${IMPL}, args=$*"

    if [ "$#" -eq 0 ]; then
        # 未传 shape：尝试用 default shape
        if default_shape="$(default_args_for "$OP")"; then
            # custom 默认追加 --mode raw
            if [ "$IMPL" = "custom" ]; then
                default_shape="${default_shape} --mode raw"
            fi
            warn "未指定 shape，使用 default: ${default_shape}"
            # shellcheck disable=SC2086
            set -- $default_shape
        else
            err "算子 ${OP} 未配置 default shape，请显式传入 shape 参数"
            err "示例: bash run_unified.sh ${OP} <shape_args...>"
            exit 1
        fi
    fi

    run_one_op_collect "$OP" "$IMPL" "$@"
    generate_report "$OP" "${OP}_${IMPL}"
fi

echo ""
ok "完成"
