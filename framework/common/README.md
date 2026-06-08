# framework/common/

跨路径共用的通用工具，被 `src/` 下 `perf_*.cpp`（aclnn 路径）和 `direct/` 下 `*_perf.asc`（Direct Invoke 路径）共同调用。

## 未来文件

- `golden_cpu.h` — CPU 侧 golden 参考计算，供精度对比。
- `verify.h` — 设备输出与 golden 的结果校验（容差、误差统计）。
- `credibility.py` — 性能数据可信度评估（稳定性、置信区间）。
- `report.py` — 评测报告生成（多维指标汇总、对比展示）。
- `run_msprof.sh` — 统一的 msprof 性能采集入口脚本。

工具保持与具体算子解耦，新增算子无需修改本目录。
