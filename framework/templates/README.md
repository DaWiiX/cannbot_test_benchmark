# framework/templates/

存放 Direct Invoke kernel 模板与 Reverse kernel 编写指南，供新增 adv_api 路径算子快速派生。

## 未来文件

- `direct_invoke_template.asc.tmpl` — Direct Invoke kernel 的标准骨架模板，包含 host/device 通用结构。
- `REVERSE_KERNEL_GUIDE.md` — Reverse kernel（从已有实现反推 Direct Invoke 版本）的编写规范与流程。

新增算子时优先复制模板再做最小改动，保持 Direct Invoke 路径的一致性与可维护性。
