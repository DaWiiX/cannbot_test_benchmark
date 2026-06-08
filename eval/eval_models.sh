#!/bin/bash
# ============================================================================
# eval_models.sh — 以模型为单位的评测编排脚本
#
# 用法：
#   bash eval/eval_models.sh                  # 跑所有模型
#   bash eval/eval_models.sh deepseek-v4-pro  # 只跑指定模型
#   DEBUG=1 bash eval/eval_models.sh          # 空跑（只检查 vendor 存在性）
#
# 依赖：
#   - build/bin/perf_{silu,gelu,layer_norm,matmul}  框架 perf 二进制
#   - configs/{silu,gelu,layer_norm,matmul}.json     标准 shape 配置
#   - create_vendors.sh                               vendor 管理脚本
# ============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$SCRIPT_DIR"
EXT_PROJECTS_ROOT="${EXT_PROJECTS_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"

# ── 颜色 ───────────────────────────────────────────────────────────────────
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color

info()  { echo -e "${CYAN}[INFO]${NC}  $1"; }
ok()    { echo -e "${GREEN}[OK]${NC}    $1"; }
warn()  { echo -e "${YELLOW}[WARN]${NC}  $1"; }
error() { echo -e "${RED}[ERROR]${NC} $1"; }

# ═══════════════════════════════════════════════════════════════════════════
# 1. MODEL 定义
# ═══════════════════════════════════════════════════════════════════════════

declare -A VENDOR_RUN_MAP
declare -A MODEL_OPS_MAP
declare -A PERF_BIN_MAP
declare -A CONFIG_FILE_MAP
declare -A CREATE_VENDOR_OP

# 模型/算子 → create_vendors.sh 中的 op_name 键
CREATE_VENDOR_OP["deepseek-v4-pro/silu"]="silu"
CREATE_VENDOR_OP["deepseek-v4-pro/gelu"]="gelu"
CREATE_VENDOR_OP["deepseek-v4-pro/layernorm"]="layer_norm"
CREATE_VENDOR_OP["deepseek-v4-pro/matmul"]="matmul"
CREATE_VENDOR_OP["deepseek-v4-flash/silu"]="silu"
CREATE_VENDOR_OP["deepseek-v4-flash/gelu"]="gelu"
CREATE_VENDOR_OP["glm/matmul"]="matmul_glm"

# 模型 → (算子列表)
MODEL_OPS_MAP["deepseek-v4-flash"]="silu gelu"
MODEL_OPS_MAP["deepseek-v4-pro"]="silu gelu layernorm matmul"
MODEL_OPS_MAP["glm"]="matmul"

# 模型/算子 → vendor .run 路径
# 注：matmul 在多模型间 vendor_name 冲突（都叫 matmul_custom），由 create_vendors.sh 管理
VENDOR_RUN_MAP["deepseek-v4-flash/silu"]="${EXT_PROJECTS_ROOT}/cannbot_test_claude_deepseek_v4flash/operators/silu/build/custom_opp_ubuntu_aarch64.run"
VENDOR_RUN_MAP["deepseek-v4-flash/gelu"]="${EXT_PROJECTS_ROOT}/cannbot_test_claude_deepseek_v4flash/operators/gelu/build/custom_opp_ubuntu_aarch64.run"
VENDOR_RUN_MAP["deepseek-v4-pro/gelu"]="${EXT_PROJECTS_ROOT}/cannbot_test_claude_deepseek_gelu/operators/gelu/build/custom_opp_ubuntu_aarch64.run"
VENDOR_RUN_MAP["deepseek-v4-pro/silu"]="${EXT_PROJECTS_ROOT}/cannbot_test_claude_deepseek_silu/operators/silu/build/custom_opp_ubuntu_aarch64.run"
VENDOR_RUN_MAP["deepseek-v4-pro/layernorm"]="${EXT_PROJECTS_ROOT}/cannbot_test_claude_deepseek_layernorm/operators/layer_norm/build/custom_opp_ubuntu_aarch64.run"
VENDOR_RUN_MAP["deepseek-v4-pro/matmul"]="${EXT_PROJECTS_ROOT}/cannbot_test_claude_deepseek_matmul/operators/matmul/build/custom_opp_ubuntu_aarch64.run"
VENDOR_RUN_MAP["glm/matmul"]="${EXT_PROJECTS_ROOT}/cannbot_test_claude_glm_matmul/operators/matmul/build/custom_opp_ubuntu_aarch64.run"

# 算子 → 框架 perf 二进制（相对项目根目录）
PERF_BIN_MAP["silu"]="build/bin/perf_silu"
PERF_BIN_MAP["gelu"]="build/bin/perf_gelu"
PERF_BIN_MAP["layernorm"]="build/bin/perf_layer_norm"
PERF_BIN_MAP["matmul"]="build/bin/perf_matmul"

# 算子 → config 文件（注意 layernorm 对应文件名是 layer_norm.json）
CONFIG_FILE_MAP["silu"]="configs/silu.json"
CONFIG_FILE_MAP["gelu"]="configs/gelu.json"
CONFIG_FILE_MAP["layernorm"]="configs/layer_norm.json"
CONFIG_FILE_MAP["matmul"]="configs/matmul.json"

# ═══════════════════════════════════════════════════════════════════════════
# 2. 辅助函数
# ═══════════════════════════════════════════════════════════════════════════

RESULTS_ROOT="eval/results"
TIMESTAMP=$(date '+%Y%m%d_%H%M%S')
TOTAL_OK=0
TOTAL_SKIP=0
TOTAL_FAIL=0

# 记录失败（供最后汇总）
declare -A FAILED_OPS

# ── 时间戳 ──
timestamp() {
    echo -e "${BLUE}[$(date '+%Y-%m-%d %H:%M:%S')]${NC} $*"
}

# ── 醒目分隔线 ──
separator() {
    local label="$1"
    local width=72
    local dashes=$(printf '%*s' "$width" | tr ' ' '=')
    echo ""
    echo -e "${CYAN}${dashes}${NC}"
    echo -e "${CYAN}==  ${label}${NC}"
    echo -e "${CYAN}${dashes}${NC}"
    echo ""
}

# ── 检查 vendor .run 是否存在 ──
check_vendor_run() {
    local vendor_run="$1"
    if [ -z "$vendor_run" ]; then
        return 1
    fi
    if [ ! -f "$vendor_run" ]; then
        return 1
    fi
    return 0
}

# ── 确认 perf 二进制存在 ──
check_perf_bin() {
    local perf_bin="$1"
    if [ ! -f "$perf_bin" ] || [ ! -x "$perf_bin" ]; then
        return 1
    fi
    return 0
}

# ── 运行单个 op 的 benchmark ──
run_one_op() {
    local model="$1"
    local op="$2"
    local model_op_key="${model}/${op}"
    local vendor_run="${VENDOR_RUN_MAP["${model_op_key}"]}"
    local vendor_op="${CREATE_VENDOR_OP["${model_op_key}"]}"
    local perf_bin="${PERF_BIN_MAP["${op}"]}"
    local output_dir="${RESULTS_ROOT}/${model}/${op}"
    local config_file="${CONFIG_FILE_MAP["${op}"]}"

    separator "${model_op_key}"

    # ── 检查 vendor .run ──
    if ! check_vendor_run "$vendor_run"; then
        warn "${model_op_key}: vendor .run 不存在 (${vendor_run:-未配置})，跳过"
        TOTAL_SKIP=$((TOTAL_SKIP + 1))
        FAILED_OPS["${model_op_key}"]="vendor_missing"
        return 0
    fi
    ok "vendor .run 存在: $(basename "$vendor_run")"

    if [ -z "$vendor_op" ]; then
        warn "${model_op_key}: 未配置 CREATE_VENDOR_OP 映射，跳过"
        TOTAL_SKIP=$((TOTAL_SKIP + 1))
        FAILED_OPS["${model_op_key}"]="vendor_op_unmapped"
        return 0
    fi
    ok "create_vendors op: ${vendor_op}"

    # ── 检查 perf 二进制 ──
    if ! check_perf_bin "$perf_bin"; then
        warn "${model_op_key}: perf 二进制不存在 (${perf_bin})，跳过"
        TOTAL_SKIP=$((TOTAL_SKIP + 1))
        FAILED_OPS["${model_op_key}"]="perf_missing"
        return 0
    fi
    ok "perf 二进制存在: ${perf_bin}"

    # ── 检查 config 文件 ──
    if [ ! -f "$config_file" ]; then
        warn "${model_op_key}: config 文件不存在 (${config_file})，跳过"
        TOTAL_SKIP=$((TOTAL_SKIP + 1))
        FAILED_OPS["${model_op_key}"]="config_missing"
        return 0
    fi
    ok "config 文件存在: ${config_file}"

    # ── 创建输出目录 ──
    mkdir -p "$output_dir"

    # DEBUG 模式：只打标记
    if [ "${DEBUG:-0}" = "1" ]; then
        timestamp "[DEBUG] 跳过安装/benchmark/卸载步骤"
        echo ""
        return 0
    fi

    # ── 安装 vendor ──
    timestamp "安装 vendor..."
    echo ">>> bash create_vendors.sh install \"${vendor_op}\""
    if ! bash create_vendors.sh install "${vendor_op}" 2>&1 | tail -5; then
        error "${model_op_key}: vendor 安装失败，跳过"
        TOTAL_FAIL=$((TOTAL_FAIL + 1))
        FAILED_OPS["${model_op_key}"]="install_failed"
        return 0
    fi
    ok "vendor 安装完成"

    # ── 解析 vendor lib 路径（供 perf -l 使用） ──
    # 从 create_vendors.sh 中查表获取 vendor_name，然后构建 .so 路径
    local vendor_name=""
    case "$vendor_op" in
        gelu)        vendor_name="gelu_custom" ;;
        silu)        vendor_name="silu_custom" ;;
        layer_norm)  vendor_name="layer_norm_custom" ;;
        matmul)      vendor_name="matmul_custom" ;;
        matmul_glm)  vendor_name="matmul_custom" ;;
        *)           vendor_name="${vendor_op}_custom" ;;
    esac
    local vendor_lib="${ASCEND_HOME_PATH}/opp/vendors/${vendor_name}/op_api/lib/libcust_opapi.so"
    if [ -f "$vendor_lib" ]; then
        ok "vendor lib: $vendor_lib"
    else
        warn "vendor lib 不存在: $vendor_lib（custom 路径将自动退回到 official）"
        vendor_lib=""
    fi

    # ── 跑 benchmark 所有 shape ──
    timestamp "开始 benchmark..."
    echo ""

    # 使用 Python 解析 shape 并调用 perf（通过环境变量传参，避免 bash 双引号扩展）
    EVAL_OP="$op" \
    EVAL_PERF_BIN="$perf_bin" \
    EVAL_OUTPUT_DIR="$output_dir" \
    EVAL_CONFIG_FILE="$config_file" \
    EVAL_VENDOR_LIB="$vendor_lib" \
    python3 - <<'PYEOF'
import json, subprocess, sys, os, re

op = os.environ['EVAL_OP']
perf_bin = os.environ['EVAL_PERF_BIN']
output_dir = os.environ['EVAL_OUTPUT_DIR']
config_file = os.environ['EVAL_CONFIG_FILE']
vendor_lib = os.environ.get('EVAL_VENDOR_LIB', '')

with open(config_file) as f:
    config = json.load(f)

# 从 config 中提取 shape 列表
shapes_raw = config.get('test_shapes', [config])

for i, shape_cfg in enumerate(shapes_raw):
    # 根据 op 类型构建命令行参数和标签
    if op == 'silu' or op == 'gelu':
        shape_val = shape_cfg.get('shape', [65536])[0]
        args = [str(shape_val)]
        label = str(shape_val)
    elif op == 'layernorm':
        input_shape = shape_cfg.get('input_shape', [1024, 1024])
        norm_shape = shape_cfg.get('normalized_shape', [1024])
        args = [','.join(map(str, input_shape)), ','.join(map(str, norm_shape))]
        label = 'x'.join(map(str, input_shape)) + '_n' + 'x'.join(map(str, norm_shape))
    elif op == 'matmul':
        m_dim = shape_cfg.get('M', 1024)
        k_dim = shape_cfg.get('K', 1024)
        n_dim = shape_cfg.get('N', 1024)
        args = [str(m_dim), str(k_dim), str(n_dim)]
        label = f'{m_dim}x{k_dim}x{n_dim}'
    else:
        print(f'Unknown op: {op}')
        sys.exit(1)

    out_file = os.path.join(output_dir, f'shape_{i:03d}_{label}.json')
    desc = shape_cfg.get('desc', '')

    # 跑 perf（-t both：official + custom 两组数据，custom 通过 -l 加载 vendor 的 libcust_opapi.so）
    impl_type = 'both' if vendor_lib else 'official'
    cmd = [perf_bin] + args + ['-t', impl_type, '-i', '10', '-w', '3']
    if vendor_lib:
        cmd += ['-l', vendor_lib]

    print(f'  [{op}] shape={label} ({desc})  >>> {" ".join(cmd[-6:])}')
    sys.stdout.flush()

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)

        # 保存原始输出到 JSON 文件（perf 可能输出多行，每行一个 JSON）
        with open(out_file, 'w') as f:
            f.write(result.stdout)

        # 解析 avg_ms 用于实时展示（可能 official + custom 两组）
        avg_lines = []
        for line in result.stdout.strip().split('\n'):
            if line.startswith('{') and '"avg_ms"' in line:
                m_avg = re.search(r'"avg_ms":\s*([\d.]+)', line)
                m_type = re.search(r'"op_type":\s*"(\w+)"', line)
                if m_avg:
                    op_type = m_type.group(1) if m_type else '?'
                    avg_lines.append((op_type, float(m_avg.group(1))))

        if avg_lines:
            for op_type, avg_ms in avg_lines:
                print(f'    {op_type:>8s}: avg={avg_ms:.4f} ms')
        else:
            stderr_tail = result.stderr.strip()[-200:] if result.stderr.strip() else ''
            if stderr_tail:
                print(f'    stderr: {stderr_tail}')
            elif result.stdout.strip():
                print(f'    stdout (non-JSON): {result.stdout.strip()[-200:]}')
            else:
                print('    (no output)')

    except subprocess.TimeoutExpired:
        print('    TIMEOUT (>300s)')
        with open(out_file, 'w') as f:
            f.write(json.dumps({'status': 'timeout', 'shape': label}))

    except Exception as e:
        print(f'    ERROR: {e}')
        with open(out_file, 'w') as f:
            f.write(json.dumps({'status': 'error', 'shape': label, 'message': str(e)}))
PYEOF
    perf_exit=$?
    if [ $perf_exit -ne 0 ]; then
        warn "${model_op_key}: 部分 shape 失败 (Python exit=${perf_exit})"
    fi
    echo ""

    # ── 卸载 vendor ──
    timestamp "卸载 vendor..."
    echo ">>> bash create_vendors.sh uninstall"
    bash create_vendors.sh uninstall 2>&1 | tail -3
    ok "vendor 卸载完成"

    # matmul 特殊处理：确认卸载干净
    if [ "${op}" = "matmul" ]; then
        local status_out
        status_out=$(bash create_vendors.sh status 2>&1 | head -3)
        ok "matmul vendor 状态: ${status_out}"
    fi

    TOTAL_OK=$((TOTAL_OK + 1))
}

# ── 生成汇总 JSON ──
generate_summary() {
    local summary_file="${RESULTS_ROOT}/summary.json"
    local report_file="${RESULTS_ROOT}/eval_${TIMESTAMP}.md"

    separator "生成评测报告"

    EVAL_RESULTS_ROOT="${RESULTS_ROOT}" \
    EVAL_TIMESTAMP="${TIMESTAMP}" \
    EVAL_TOTAL_OK="${TOTAL_OK}" \
    EVAL_TOTAL_SKIP="${TOTAL_SKIP}" \
    EVAL_TOTAL_FAIL="${TOTAL_FAIL}" \
    python3 - <<'PYEOF'
import json, os, re

results_root = os.environ['EVAL_RESULTS_ROOT']
summary = {
    'timestamp': os.environ['EVAL_TIMESTAMP'],
    'models': {},
    'summary': {
        'ok': int(os.environ['EVAL_TOTAL_OK']),
        'skip': int(os.environ['EVAL_TOTAL_SKIP']),
        'fail': int(os.environ['EVAL_TOTAL_FAIL'])
    }
}

# 遍历 results 目录收集所有 shape 结果
if not os.path.isdir(results_root):
    print(f'  (results 目录不存在: {results_root})')
    raise SystemExit(0)

models = sorted(os.listdir(results_root))
for model in models:
    model_path = os.path.join(results_root, model)
    if not os.path.isdir(model_path):
        continue
    summary['models'][model] = {}
    ops = sorted(os.listdir(model_path))
    for op in ops:
        op_path = os.path.join(model_path, op)
        if not os.path.isdir(op_path):
            continue
        summary['models'][model][op] = {'shapes': []}
        for fname in sorted(os.listdir(op_path)):
            if not fname.endswith('.json'):
                continue
            fpath = os.path.join(op_path, fname)
            try:
                with open(fpath) as f:
                    content = f.read().strip()
                # 逐行解析（perf 可能输出多行 JSON）
                results = []
                for line in content.split('\n'):
                    line = line.strip()
                    if line.startswith('{'):
                        try:
                            results.append(json.loads(line))
                        except json.JSONDecodeError:
                            pass
                if results:
                    entry = {'file': fname, 'results': results}
                else:
                    entry = {'file': fname, 'results': [], 'raw': content[:200]}
            except Exception as e:
                entry = {'file': fname, 'error': str(e)}
            summary['models'][model][op]['shapes'].append(entry)

eval_summary_file = os.path.join(results_root, 'summary.json')
with open(eval_summary_file, 'w') as f:
    json.dump(summary, f, indent=2)

print(f'  汇总已保存: {eval_summary_file}')

# 打印汇总表
print('')
print('  ' + '-' * 90)
print('  {:20s} {:12s} {:>8s} {:>12s} {:>12s} {:>10s}'.format('Model', 'Op', 'Shapes', 'Custom_avg', 'Official_avg', 'Speedup'))
print('  ' + '-' * 90)
for model in models:
    model_path = os.path.join(results_root, model)
    if not os.path.isdir(model_path):
        continue
    ops = sorted(os.listdir(model_path))
    for op in ops:
        op_path = os.path.join(model_path, op)
        if not os.path.isdir(op_path):
            continue
        shape_count = 0
        custom_vals = []
        official_vals = []
        for fname in sorted(os.listdir(op_path)):
            if not fname.endswith('.json'):
                continue
            shape_count += 1
            fpath = os.path.join(op_path, fname)
            try:
                with open(fpath) as f:
                    content = f.read()
                for line in content.split('\n'):
                    if line.startswith('{') and '"avg_ms"' in line:
                        m_avg = re.search(r'"avg_ms":\s*([\d.]+)', line)
                        m_type = re.search(r'"op_type":\s*"(\w+)"', line)
                        if m_avg and m_type:
                            v = float(m_avg.group(1))
                            if m_type.group(1) == 'custom':
                                custom_vals.append(v)
                            elif m_type.group(1) == 'official':
                                official_vals.append(v)
            except Exception:
                pass
        c_avg = (sum(custom_vals)/len(custom_vals)) if custom_vals else None
        o_avg = (sum(official_vals)/len(official_vals)) if official_vals else None
        c_str = f'{c_avg:.4f}' if c_avg is not None else 'N/A'
        o_str = f'{o_avg:.4f}' if o_avg is not None else 'N/A'
        speedup = f'{o_avg/c_avg:.2f}x' if (c_avg and o_avg and c_avg > 0) else 'N/A'
        print(f'  {model:20s} {op:12s} {shape_count:>8d} {c_str:>12s} {o_str:>12s} {speedup:>10s}')
print('  ' + '-' * 90)
PYEOF
    echo ""
    info "评测完成: OK=${TOTAL_OK}  SKIP=${TOTAL_SKIP}  FAIL=${TOTAL_FAIL}"
}

# ═══════════════════════════════════════════════════════════════════════════
# 3. 主流程
# ═══════════════════════════════════════════════════════════════════════════

# 确认在项目根目录
if [ ! -f "create_vendors.sh" ]; then
    error "请在项目根目录运行: cd cannbot_test_benchmark && bash eval/eval_models.sh"
    exit 1
fi

separator "CANN 自动生成算子评测 — 模型级编排"
timestamp "工作目录: $(pwd)"
timestamp "时间戳: ${TIMESTAMP}"
if [ "${DEBUG:-0}" = "1" ]; then
    info "DEBUG=1 模式：跳过实际安装/benchmark/卸载"
fi

# 确定目标模型列表
TARGET_MODEL="$1"
MODELS_TO_RUN=()

if [ -n "$TARGET_MODEL" ]; then
    if [[ -v "MODEL_OPS_MAP[$TARGET_MODEL]" ]]; then
        MODELS_TO_RUN=("$TARGET_MODEL")
        info "限定模型: ${TARGET_MODEL}"
    else
        error "未知模型: ${TARGET_MODEL}"
        echo "  可用模型: ${!MODEL_OPS_MAP[*]}"
        exit 1
    fi
else
    MODELS_TO_RUN=("${!MODEL_OPS_MAP[@]}")
    info "运行所有模型: ${MODELS_TO_RUN[*]}"
fi

echo ""

# 预处理：检查所有 vendor 存在性（.run + create_vendors.sh 映射）
separator "预检 vendor 文件"
for model in "${MODELS_TO_RUN[@]}"; do
    ops="${MODEL_OPS_MAP[$model]}"
    for op in $ops; do
        vendor_run_path="${VENDOR_RUN_MAP["${model}/${op}"]}"
        vendor_op="${CREATE_VENDOR_OP["${model}/${op}"]}"
        if check_vendor_run "$vendor_run_path"; then
            ok "${model}/${op}: vendor .run 存在 (${vendor_run_path##*/})"
        else
            warn "${model}/${op}: vendor .run 不存在"
        fi
        if [ -n "$vendor_op" ]; then
            ok "${model}/${op}: create_vendors op=${vendor_op}"
        else
            warn "${model}/${op}: 未配置 CREATE_VENDOR_OP 映射"
        fi
    done
done
echo ""

# 逐模型、逐 op 跑
for model in "${MODELS_TO_RUN[@]}"; do
    ops="${MODEL_OPS_MAP[$model]}"
    for op in $ops; do
        run_one_op "$model" "$op"
    done
done

# 生成汇总
generate_summary