# framework/routing/

算子路径分流：根据算子类型决定走哪条评测路径。

- **TBE 路径** — 使用 vendor 算子库 + aclnn 接口（对应 `src/` 下的 `perf_*.cpp`）。
- **adv_api 路径** — 使用 Direct Invoke（对应 `direct/` 下的 `*_perf.asc`）。

## 关键文件

- `detect_path.py` — 输入算子名/特征，输出应走的路径（tbe / adv_api），供上层评测入口统一分发。

分流逻辑集中在此，避免在各算子用例中散落判断。
