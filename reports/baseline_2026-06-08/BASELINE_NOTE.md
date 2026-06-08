# Baseline Snapshot — 2026-06-08

## 快照时间
2026-06-08

## Git 状态
- **Git HEAD**: N/A（当前目录 `<repo>` 不是 git 仓库，`git rev-parse HEAD` 返回 `fatal: not a git repository`）
- **Git status (`git status --short`)**: N/A（同上，无法获取）

## 复制文件清单
从 `reports/` 目录复制到本目录的文件：

- `benchmark_report.md`
- `full_benchmark_report.md`
- `gelu_benchmark_report.md`
- `vendor_verification_report.md`

### Perf JSON 数据
未发现任何 perf JSON 数据：
- `reports/` 下无 `.json` 文件
- 全项目 `find . -name "*.json" -path "*/reports/*" -o -name "perf_*.json"` 命令无任何输出

未执行 build / perf 运行（按任务边界要求，仅基于现有产物建立基线）。

## 说明
此目录为统一框架改造前的基线，仅供回归对比。
