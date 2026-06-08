#!/bin/bash
# CANN 自定义算子 Vendor 管理工具
#
# 用法:
#   bash create_vendors.sh install          # 安装所有自定义算子到 vendor
#   bash create_vendors.sh install gelu     # 仅安装指定算子
#   bash create_vendors.sh uninstall        # 卸载所有 vendor
#   bash create_vendors.sh status           # 查看当前 vendor 状态
#
# 工作原理：
#   从各项目的 _CPack_Packages 中复制完整的 vendor 结构到
#   ${ASCEND_HOME_PATH}/opp/vendors/<vendor_name>/
#   并通过 config.ini 的 load_priority 注册到 CANN 运行时。
#   注册后，aclnnXxx 调用将路由到自定义 kernel 在 NPU 上执行。

set -e

VENDOR_BASE="${ASCEND_HOME_PATH}/opp/vendors"
CONFIG_INI="$VENDOR_BASE/config.ini"
PROJECTS_ROOT="${PROJECTS_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"

# 算子名 -> vendor_name
declare -A VENDOR_NAMES
VENDOR_NAMES["gelu"]="gelu_custom"
VENDOR_NAMES["silu"]="silu_custom"
VENDOR_NAMES["layer_norm"]="layer_norm_custom"
VENDOR_NAMES["matmul"]="matmul_custom"
VENDOR_NAMES["matmul_glm"]="matmul_custom"
VENDOR_NAMES["batch_norm"]="batchnorm_custom"
VENDOR_NAMES["matmul_softmax"]="matmul_softmax_custom"

# 算子名 -> 项目路径
declare -A PROJECT_PATHS
PROJECT_PATHS["gelu"]="$PROJECTS_ROOT/cannbot_test_claude_deepseek_gelu/operators/gelu"
PROJECT_PATHS["silu"]="$PROJECTS_ROOT/cannbot_test_claude_deepseek_silu/operators/silu"
PROJECT_PATHS["layer_norm"]="$PROJECTS_ROOT/cannbot_test_claude_deepseek_layernorm/operators/layer_norm"
PROJECT_PATHS["matmul"]="$PROJECTS_ROOT/cannbot_test_claude_deepseek_matmul/operators/matmul"
PROJECT_PATHS["matmul_glm"]="$PROJECTS_ROOT/cannbot_test_claude_glm_matmul/operators/matmul"
PROJECT_PATHS["batch_norm"]="$PROJECTS_ROOT/cannbot_test_claude_deepseek/operators/batchnorm"
PROJECT_PATHS["matmul_softmax"]="$PROJECTS_ROOT/cannbot_test_claude_deepseek/operators/matmul_softmax"

install_vendor() {
    local op_name=$1
    local vendor_name="${VENDOR_NAMES[$op_name]}"
    local project_path="${PROJECT_PATHS[$op_name]}"

    if [ -z "$vendor_name" ]; then
        echo "[ERROR] 未知算子: $op_name"
        return 1
    fi

    # 从 _CPack_Packages 中查找完整的 vendor 结构
    local pkg_vendor_dir="$project_path/build/_CPack_Packages/Linux/External/custom_opp_ubuntu_aarch64.run/packages/vendors/$vendor_name"

    if [ ! -d "$pkg_vendor_dir" ]; then
        echo "[WARN] 未找到编译产物: $op_name ($pkg_vendor_dir)"
        return 1
    fi

    local vendor_dir="$VENDOR_BASE/$vendor_name"

    # 删除旧目录
    if [ -d "$vendor_dir" ]; then
        rm -rf "$vendor_dir"
    fi

    # 复制完整的 vendor 结构（包含 kernel .o、配置、.so 等）
    cp -r "$pkg_vendor_dir" "$vendor_dir"
    echo "[OK] 已安装 vendor: $vendor_name"
}

uninstall_all() {
    echo "清理所有 vendor..."
    if [ ! -d "$VENDOR_BASE" ]; then
        echo "[OK] vendor 目录不存在"
        return 0
    fi

    for vendor_name in "${VENDOR_NAMES[@]}"; do
        local vendor_dir="$VENDOR_BASE/$vendor_name"
        if [ -d "$vendor_dir" ]; then
            rm -rf "$vendor_dir"
            echo "[OK] 已删除: $vendor_name"
        fi
    done

    if [ -f "$CONFIG_INI" ]; then
        rm -f "$CONFIG_INI"
        echo "[OK] 已清除 config.ini"
    fi
}

write_config() {
    local vendor_names=("$@")
    mkdir -p "$VENDOR_BASE"
    local load_priority=$(IFS=,; echo "${vendor_names[*]}")
    echo "load_priority=$load_priority" > "$CONFIG_INI"
    echo "[OK] 已写入 config.ini: load_priority=$load_priority"
}

show_status() {
    echo "Vendor 状态:"
    echo "  目录: $VENDOR_BASE"
    echo ""

    if [ ! -d "$VENDOR_BASE" ]; then
        echo "  (vendor 目录不存在)"
        return 0
    fi

    echo "  已安装的 vendor:"
    for op in "${!VENDOR_NAMES[@]}"; do
        local vendor_name="${VENDOR_NAMES[$op]}"
        local vendor_dir="$VENDOR_BASE/$vendor_name"
        if [ -d "$vendor_dir" ]; then
            echo "    [✓] $op -> $vendor_name"
        else
            echo "    [ ] $op -> $vendor_name"
        fi
    done

    echo ""
    if [ -f "$CONFIG_INI" ]; then
        echo "  config.ini:"
        cat "$CONFIG_INI" | sed 's/^/    /'
    else
        echo "  config.ini: (不存在)"
    fi
}

# ===================== 主流程 =====================

ACTION="${1:-help}"
OPS="${2:-}"

case "$ACTION" in
    install)
        echo "=============================================="
        echo "安装自定义算子 Vendor"
        echo "=============================================="

        # 先清理
        uninstall_all
        echo ""

        installed=()
        if [ -n "$OPS" ]; then
            for op in $(echo "$OPS" | tr ',' ' '); do
                if install_vendor "$op"; then
                    installed+=("${VENDOR_NAMES[$op]}")
                fi
            done
        else
            for op in "${!VENDOR_NAMES[@]}"; do
                if install_vendor "$op"; then
                    installed+=("${VENDOR_NAMES[$op]}")
                fi
            done
        fi

        if [ ${#installed[@]} -gt 0 ]; then
            write_config "${installed[@]}"
        fi

        echo ""
        show_status
        ;;
    uninstall)
        echo "=============================================="
        echo "卸载所有 Vendor"
        echo "=============================================="
        uninstall_all
        ;;
    status)
        show_status
        ;;
    *)
        echo "用法: $0 {install|uninstall|status} [算子名]"
        echo ""
        echo "  install [gelu,silu,...]  安装 vendor（默认全部）"
        echo "  uninstall                卸载所有 vendor"
        echo "  status                   查看当前状态"
        exit 1
        ;;
esac
