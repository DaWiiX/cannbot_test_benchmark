# operators/

本目录存放各算子的性能归档数据。

## 目录结构

每个算子一个子目录，内部结构遵循官方 `ops-profiling` skill 约定：

```
operators/
├── <op_name>/
│   ├── README.md          # 算子测试路径说明
│   └── docs/
│       └── perf/
│           └── round_NNN/ # 由 perf_summary.py 自动创建
│               └── summary.txt
```

## 当前算子

- `silu/`、`layernorm/`、`matmul/` — 均为 adv_api 路径，使用 Direct Invoke 测试。

## 采集方法

性能数据采集与归档方法见 `.claude/skills/ops-profiling/SKILL.md`。
