// Silu TilingData - 纯 C++ 结构体，kernel 和 host 共用
// 从 cannbot_test_claude_deepseek_silu/operators/silu/op_kernel/arch22/silu_tiling_data.h 提取

#ifndef SILU_TILING_H
#define SILU_TILING_H

#include <cstdint>

struct SiluTilingData {
    int64_t dim0 = 0;
    int64_t blockFormer = 0;
    int64_t blockNum = 0;
    int64_t ubFormer = 0;
    int64_t ubLoopOfFormerBlock = 0;
    int64_t ubTailOfFormerBlock = 0;
    int64_t ubLoopOfTailBlock = 0;
    int64_t ubTailOfTailBlock = 0;
    int64_t ubAlignedTailOfTailBlock = 0;
};

#endif // SILU_TILING_H
