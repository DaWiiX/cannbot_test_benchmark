# eval/ — 跨模型批量评测

以「模型」为单位评测 vendor 算子（外部 `cannbot_test_claude_*` 项目编译出的 vendor 包）。

## 主入口

### eval_models.sh
跨模型 × 算子 × shape 三维批量评测。

```bash
# 前置：外部项目需先 build 出 vendor .run 包
export EXT_PROJECTS_ROOT=/path/to/parent_dir
bash eval/eval_models.sh deepseek-v4-pro
```

流程：
1. 检查每个 (model, op) 对应的 vendor `_CPack_Packages/` 是否存在
2. 对每个 op：install vendor → 跑全部 shape (`configs/<op>.json`) → uninstall
3. 每个 shape 输出 JSON 到 `eval/results/<model>/<op>/shape_NNN_<label>.json`

每个 shape 同时跑 `-t both`（official + custom），便于直接对比。

### generate_report.py
解析 `eval/results/` 下所有 JSON，生成 6 章节 markdown 报告。

```bash
python3 eval/generate_report.py
# 输出: eval/eval_<timestamp>.md
```

报告结构：
1. 摘要（数据点总数 / 可信比例 / 总耗时）
2. 可信度筛选概览（按 model × op 维度）
3. 仅含可信数据的对比表
4. 各模型详细数据（含不可信项的诊断）
5. 最终结论与建议
6. 完整原始数据汇总

## results/ — Demo 数据

提交了一次真实评测的 35 个数据点作为参考（模型：deepseek-v4-pro × 4 算子 + glm × matmul）。

关键发现见 `eval_20260608_165203.md`：可信度筛选识别出 27/35 数据不可信，框架成功避免"虚假胜利"误报。

## 添加新模型

修改 `eval_models.sh` 顶部的关联数组（4 处）：
- `MODEL_OPS_MAP["<model>"]="<op1> <op2>"`
- `VENDOR_RUN_MAP["<model>/<op>"]="<EXT_PROJECTS_ROOT>/<project>/.../custom_opp_*.run"`
- `CREATE_VENDOR_OP["<model>/<op>"]="<op_key_in_create_vendors.sh>"`
- `PERF_BIN_MAP["<op>"]="build/bin/perf_<op>"`（如果是新算子）
