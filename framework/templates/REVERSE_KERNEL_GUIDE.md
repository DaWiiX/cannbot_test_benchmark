# Reverse Kernel 编写指南

## What & Why

Reverse kernel 是**可信性验证（trustworthiness verification）**的关键手段。
它故意让 kernel 做一个与原算子**完全不同**的计算（例如 `y = x + 1` 取代 `y = Silu(x)`），
然后将输出与 golden（CPU/官方实现）做对比：**若结果不等于 golden，则证明你的 kernel 确实在执行自定义代码**，
而没有被框架/编译器悄悄路由到官方实现，也没有因为 launch 失败而保留输入残留值。
没有 reverse 验证，性能数据可能毫无意义——一个"快"的 kernel 也许根本没运行。

## 命名约定

- 原算子：`<op>`（如 `silu_raw`、`gelu_tpipe`、`matmul_basic`）
- 反向版本：`<op>_reverse`（如 `silu_reverse`、`gelu_reverse`、`matmul_reverse`）
- 也可使用 `_verify` 后缀（如 `silu_verify`），两者等价。

## 通用模式（ASC 伪代码）

```cpp
__global__ __vector__ void <op>_reverse(__gm__ half* x, __gm__ half* y, int64_t n)
{
    AscendC::InitSocState();

    AscendC::GlobalTensor<half> xGm, yGm;
    xGm.SetGlobalBuffer(x, n);
    yGm.SetGlobalBuffer(y, n);

    AscendC::LocalMemAllocator<AscendC::Hardware::UB> ub;
    auto xl = ub.Alloc<half, BLOCK_LENGTH>();
    auto yl = ub.Alloc<half, BLOCK_LENGTH>();

    // tiling 与原 kernel 完全一致
    int64_t off = AscendC::GetBlockIdx() * BLOCK_LENGTH;
    if (off >= n) return;
    int64_t cnt = n - off;
    if (cnt > BLOCK_LENGTH) cnt = BLOCK_LENGTH;
    uint32_t acnt = ((cnt + UB_ALIGN - 1) / UB_ALIGN) * UB_ALIGN;

    AscendC::DataCopy(xl, xGm[off], acnt);
    AscendC::PipeBarrier<PIPE_ALL>();
    // === 唯一差异: 用一个简单且与原算子结果不同的运算替代 ===
    REVERSE_COMPUTE(yl, xl, cnt);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::DataCopy(yGm[off], yl, acnt);
    AscendC::PipeBarrier<PIPE_ALL>();
}
```

## 三个具体示例

### 1. silu_reverse （y = x + 1）

```cpp
// 原: AscendC::Silu<half, true>(yl, xl, static_cast<uint32_t>(cnt));
AscendC::Adds(yl, xl, static_cast<half>(1.0f), static_cast<int32_t>(cnt));
```

Silu(x) = x * sigmoid(x)，对任何非 0 输入都不等于 x+1，因此 0% match 即可证明 kernel 在执行。
（参考实际实现：`cannbot-skills/bench_test/direct_invoke_bench.asc` 行 90-116 `silu_verify`）

### 2. gelu_reverse （y = x * 2）

```cpp
// 原: AscendC::Gelu(yl, xl, static_cast<uint32_t>(cnt));
AscendC::Muls(yl, xl, static_cast<half>(2.0f), static_cast<int32_t>(cnt));
```

Gelu(x) ≈ 0.5 * x * (1 + tanh(...))，与 2x 在所有非零点都不等。

### 3. matmul_reverse （y = 0，DataCopy 清零）

Matmul 的输入输出形状不同（[M,K] × [K,N] → [M,N]），无法用逐元素 Adds 替代。
解决方案：**直接对输出 UB 写 0，再 DataCopy 回 GM**：

```cpp
// 原: AscendC::Matmul(...);  // 复杂的 mmad pipeline
AscendC::Duplicate(yl, static_cast<half>(0.0f), static_cast<int32_t>(out_cnt));
// 或: AscendC::Adds(yl, yl, static_cast<half>(0.0f), static_cast<int32_t>(out_cnt));
```

任何非平凡 matmul 的 golden 都不会全 0，所以这同样能 100% 区分。

## 验证脚本集成

在 main() 中加入 `--verify` 分支：

```cpp
if (mode == "verify") {
    // 1. 跑原 kernel → out_raw
    launch_kernel(silu_raw, x, out_raw, n);
    // 2. 跑 reverse kernel → out_rev
    launch_kernel(silu_reverse, x, out_rev, n);
    // 3. 用 CPU 计算 golden（或读已存盘 .bin）
    cpu_silu(x_host, golden, n);
    // 4. 三方对比
    int raw_match  = count_close(out_raw, golden, n);   // 应 ≈ n
    int rev_match  = count_close(out_rev, golden, n);   // 应 == 0
    printf("raw  match: %d/%d (expect ≈ n)\n", raw_match, n);
    printf("rev  match: %d/%d (expect 0)\n",    rev_match, n);
    return (raw_match > n*0.99 && rev_match == 0) ? 0 : 1;
}
```

## 注意事项

- **函数签名一致**：reverse kernel 必须与原 kernel 有**完全相同的参数列表和 tiling 结构**，否则不构成可信替换。
- **只改计算，不改搬运**：保持 `DataCopy`、UB 分配、`PipeBarrier`、`BLOCK_LENGTH`、对齐策略、循环结构与原 kernel 一致——只替换中间那一行算术。
- **0% match 严格检查**：reverse 输出与 golden 的 close-match 数必须为 **0**（不是"低"，是"零"）。
  若有任何匹配，说明替换算子在该点恰好等于原算子结果（如 x=0 时 Silu(0)=0、x+1≠0，安全；但若选了 Muls(yl,xl,1.0) 替代 Silu，在 x=0 处会相等，禁止）。
  选择 reverse 公式时务必排除与原算子的交点。
- **形状不变**：reverse 输出 shape 必须与原 kernel 完全一致，下游对比脚本才能用同一份 golden。
- **不要复用 golden 缓存**：reverse 跑完后必须重新读 golden，不要让 reverse 的输出污染 golden 文件。
