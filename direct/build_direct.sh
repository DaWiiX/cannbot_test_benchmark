#!/bin/bash
# 构建所有 direct-invoke 算子
# 用法: bash direct/build_direct.sh [op_name]

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BUILD_BASE="$SCRIPT_DIR/build"

# 设置 CANN 编译环境
if [ -z "$ASCEND_HOME_PATH" ]; then
    export ASCEND_HOME_PATH=${ASCEND_HOME_PATH}
fi

# 要构建的算子列表
if [ -n "$1" ]; then
    OPS="$1"
else
    OPS="silu layernorm matmul"
fi

for op in $OPS; do
    OP_DIR="$SCRIPT_DIR/$op"
    if [ ! -d "$OP_DIR" ]; then
        echo "[SKIP] $op: 目录不存在"
        continue
    fi

    BUILD_DIR="$BUILD_BASE/$op"
    echo "[BUILD] $op -> $BUILD_DIR"
    mkdir -p "$BUILD_DIR"
    cd "$BUILD_DIR"
    cmake "$OP_DIR" -DCMAKE_BUILD_TYPE=Release 2>&1
    make -j$(nproc) 2>&1
    echo "[OK] $op: $(ls -lh $BUILD_DIR/${op}_direct 2>/dev/null | awk '{print $5}')"
done

echo ""
echo "构建完成。二进制位置: $BUILD_BASE/"
ls -la "$BUILD_BASE/"*_direct 2>/dev/null || echo "(无二进制)"
