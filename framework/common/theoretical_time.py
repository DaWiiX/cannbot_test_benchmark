"""
Theoretical time estimator for CANN/Ascend operators.

Based on ops-profiling SKILL.md §4.4:
    搬运理论耗时 = 搬运数据量(Byte) / GM 峰值带宽
    计算理论耗时 = 计算元素数 / 理论算力

Atlas A2 / A3 hardware constants. Tune via module-level constants below.
"""

# ----------------------------------------------------------------------------
# Hardware constants (Atlas A2 / A3)
# ----------------------------------------------------------------------------
GM_PEAK_BW = 1.8e12          # Byte/s
VEC_FP32_TOPS = 11.06e12     # ops/s
VEC_FP16_TOPS = 22.12e12     # FP16 算力翻倍
CUBE_FP16_TOPS = 256e12      # Cube fp16 算力（粗估，待 asc-devkit 校准）

# ----------------------------------------------------------------------------
# dtype -> bytes
# ----------------------------------------------------------------------------
_DTYPE_BYTES = {
    "fp16": 2,
    "bf16": 2,
    "fp32": 4,
    "int8": 1,
}

# ops-per-element for elementwise sub-ops
_ELEM_OPS = {
    "silu": 8,
    "gelu": 10,
    "relu": 1,
    "add": 1,
    "mul": 1,
}


def _dtype_bytes(dtype: str) -> int:
    if dtype not in _DTYPE_BYTES:
        raise ValueError(f"unsupported dtype: {dtype}")
    return _DTYPE_BYTES[dtype]


def get_compute_peak(dtype: str, op_type: str) -> float:
    """Return peak compute throughput in ops/s for the given dtype and op kind."""
    if op_type == "matmul":
        return CUBE_FP16_TOPS if dtype in ("fp16", "bf16") else CUBE_FP16_TOPS / 2
    return VEC_FP16_TOPS if dtype in ("fp16", "bf16") else VEC_FP32_TOPS


def _bound(memory_us: float, compute_us: float) -> str:
    return "memory" if memory_us > compute_us else "compute"


def _pack(memory_bytes: int, compute_ops: int, dtype: str, op_type: str,
          details: str) -> dict:
    peak_bw = GM_PEAK_BW
    peak_compute = get_compute_peak(dtype, op_type)

    memory_us = memory_bytes / peak_bw * 1e6
    compute_us = compute_ops / peak_compute * 1e6
    theoretical_us = max(memory_us, compute_us)

    return {
        "theoretical_us": theoretical_us,
        "bound_type": _bound(memory_us, compute_us),
        "memory_us": memory_us,
        "compute_us": compute_us,
        "memory_bytes": int(memory_bytes),
        "compute_ops": int(compute_ops),
        "details": details,
    }


# ----------------------------------------------------------------------------
# Per-op estimators
# ----------------------------------------------------------------------------
def _estimate_elementwise(shape: dict, dtype: str) -> dict:
    n = int(shape["n"])
    sub_op = shape.get("sub_op", "silu")
    ops_per_elem = _ELEM_OPS.get(sub_op, 1)
    db = _dtype_bytes(dtype)

    memory_bytes = 2 * n * db                # one read + one write
    compute_ops = n * ops_per_elem
    details = (f"elementwise[{sub_op}] n={n} dtype={dtype}: "
               f"mem=2*n*{db}={memory_bytes}B, ops=n*{ops_per_elem}={compute_ops}")
    return _pack(memory_bytes, compute_ops, dtype, "elementwise", details)


def _estimate_matmul(shape: dict, dtype: str) -> dict:
    M = int(shape["M"])
    K = int(shape["K"])
    N = int(shape["N"])
    db = _dtype_bytes(dtype)

    memory_bytes = (M * K + K * N + M * N) * db
    compute_ops = 2 * M * K * N              # mul + add
    details = (f"matmul M={M} K={K} N={N} dtype={dtype}: "
               f"mem=(MK+KN+MN)*{db}={memory_bytes}B, ops=2*M*K*N={compute_ops}")
    return _pack(memory_bytes, compute_ops, dtype, "matmul", details)


def _estimate_reduction(shape: dict, dtype: str) -> dict:
    n = int(shape["n"])
    axis = shape.get("reduce_axis", -1)
    db = _dtype_bytes(dtype)

    memory_bytes = n * db                    # read only; output tiny
    compute_ops = n                          # n additions
    details = (f"reduction n={n} axis={axis} dtype={dtype}: "
               f"mem=n*{db}={memory_bytes}B, ops=n={compute_ops}")
    return _pack(memory_bytes, compute_ops, dtype, "reduction", details)


def _estimate_layernorm(shape: dict, dtype: str) -> dict:
    batch = int(shape["batch"])
    dim = int(shape["dim"])
    n = batch * dim
    db = _dtype_bytes(dtype)

    memory_bytes = 4 * n * db                # x + gamma + beta + y
    compute_ops = 8 * n                      # mean + var + normalize + scale + shift
    details = (f"layernorm batch={batch} dim={dim} dtype={dtype}: "
               f"mem=4*B*D*{db}={memory_bytes}B, ops=8*B*D={compute_ops}")
    return _pack(memory_bytes, compute_ops, dtype, "layernorm", details)


def _estimate_batchnorm(shape: dict, dtype: str) -> dict:
    N = int(shape["N"])
    C = int(shape["C"])
    H = int(shape["H"])
    W = int(shape["W"])
    db = _dtype_bytes(dtype)
    nchw = N * C * H * W

    memory_bytes = 2 * nchw * db + 4 * C * 4   # x + y + mean/var/gamma/beta (fp32)
    compute_ops = 4 * nchw                     # normalize + scale + shift
    details = (f"batchnorm N={N} C={C} H={H} W={W} dtype={dtype}: "
               f"mem=2*NCHW*{db}+16C={memory_bytes}B, ops=4*NCHW={compute_ops}")
    return _pack(memory_bytes, compute_ops, dtype, "batchnorm", details)


def _estimate_softmax(shape: dict, dtype: str) -> dict:
    n = int(shape["n"])
    db = _dtype_bytes(dtype)

    memory_bytes = 2 * n * db                # one read + one write
    compute_ops = 5 * n                      # max + exp + sum + div + sub
    details = (f"softmax n={n} dtype={dtype}: "
               f"mem=2*n*{db}={memory_bytes}B, ops=5*n={compute_ops}")
    return _pack(memory_bytes, compute_ops, dtype, "softmax", details)


# ----------------------------------------------------------------------------
# Dispatcher
# ----------------------------------------------------------------------------
_DISPATCH = {
    "elementwise": _estimate_elementwise,
    "matmul": _estimate_matmul,
    "reduction": _estimate_reduction,
    "layernorm": _estimate_layernorm,
    "batchnorm": _estimate_batchnorm,
    "softmax": _estimate_softmax,
}


def estimate(op_type: str, shape: dict, dtype: str = "fp16") -> dict:
    """Estimate theoretical execution time for an op on Atlas A2/A3.

    See module docstring and SKILL.md §4.4 for the underlying model.
    """
    if op_type not in _DISPATCH:
        raise ValueError(f"unsupported op_type: {op_type}; "
                         f"expected one of {sorted(_DISPATCH)}")
    return _DISPATCH[op_type](shape, dtype)


# ----------------------------------------------------------------------------
# Self-test
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    # case 1: silu 1M fp16
    r = estimate("elementwise", {"n": 1048576}, "fp16")
    print(f"silu 1M fp16: theo={r['theoretical_us']:.2f}us bound={r['bound_type']}")

    # case 2: matmul 1024^3 fp16
    r = estimate("matmul", {"M": 1024, "K": 1024, "N": 1024}, "fp16")
    print(f"matmul 1024^3 fp16: theo={r['theoretical_us']:.2f}us bound={r['bound_type']}")

    # case 3: layernorm [1024,1024] fp16
    r = estimate("layernorm", {"batch": 1024, "dim": 1024}, "fp16")
    print(f"layernorm 1024x1024 fp16: theo={r['theoretical_us']:.2f}us bound={r['bound_type']}")

    # case 4: reduction 1M fp16
    r = estimate("reduction", {"n": 1048576}, "fp16")
    print(f"reduction 1M fp16: theo={r['theoretical_us']:.2f}us bound={r['bound_type']}")

    print("ALL ESTIMATES COMPUTED")
