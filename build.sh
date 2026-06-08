#!/bin/bash
# CANN Operator Performance Benchmark
# 构建脚本

set -e

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
BUILD_DIR="${SCRIPT_DIR}/build"

echo "=============================================="
echo "CANN Operator Performance Benchmark - Build"
echo "=============================================="

# 检查 CANN 环境
if [ -z "$ASCEND_HOME_PATH" ] && [ -z "$ASCEND_TOOLKIT_HOME" ]; then
    echo "[WARN] ASCEND_HOME_PATH or ASCEND_TOOLKIT_HOME not set"
    echo "[INFO] Using default path: /usr/local/Ascend/ascend-toolkit/latest"
fi

# 创建构建目录
mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

# CMake 配置
echo ""
echo "[INFO] Running CMake configuration..."
cmake .. \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER=g++

# 构建
echo ""
echo "[INFO] Building..."
make -j$(nproc)

echo ""
echo "=============================================="
echo "Build completed!"
echo "Binaries:"
ls -la bin/ 2>/dev/null || echo "  No binaries generated"
echo "=============================================="
