# framework/

通用、多维、可信的算子性能评测框架。

本目录提供 **模板** 与 **通用工具**，供项目内不同评测路径调用，不直接面向具体算子。

## 子目录

- `templates/` — Direct Invoke kernel 模板、Reverse kernel 编写指南，供新增算子快速派生。
- `common/` — 跨路径共用工具：CPU golden 计算、结果校验、可信度评估、报告生成、msprof 采集。
- `routing/` — 算子路径分流：根据算子类型决定走 TBE（vendor + aclnn）还是 adv_api（Direct Invoke）。

## 与现有目录的关系

- `src/` 下的 aclnn perf 用例（`perf_*.cpp`）调用 `framework/common/` 的校验与报告工具。
- `direct/` 下的 Direct Invoke 用例（`*_perf.asc`）从 `framework/templates/` 派生，并复用 `framework/common/`。
- `framework/routing/` 负责在两类路径之间分流，使上层评测入口统一。

framework 是被调用方，src/ 与 direct/ 是调用方；framework 不依赖任何具体算子实现。
