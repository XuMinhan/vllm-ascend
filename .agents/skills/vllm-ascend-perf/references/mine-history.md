# 从 vLLM‑Ascend Git 历史提取可迁移优化

## 找到起点和当天能力

用模型发布公告确定发布日。用 tag、远程 release branch、PR 的合入 SHA/日期核实 Day 0 实现。分别记录首次上架、主线合入、工具链适配和首次实测。对比该 SHA 的源码、启动例子与实测。支持矩阵、最大模型长度、默认配置和跑过的长度各有不同含义。`--all` 的范围由本地可见 refs 决定，浅克隆先确认是否能看到第一笔记录。

## 从触发条件向前和向后追

以 DeepSeek‑V4 为例。在新模型上换成实际 `architectures`、model type、runner class、op 名和失败关键字。`<ref>`、`<sha>` 和路径均需替换。检索前先确认 Git 工作目录与目标分支。

```bash
git remote -v
git rev-parse --is-shallow-repository
git for-each-ref --format='%(refname:short)' refs/remotes refs/tags
git log --all --regexp-ignore-case --grep='deepseek.v4\|dsv4' \
  --date=short --format='%ad %h %d %s' --reverse
git log --all --regexp-ignore-case \
  --grep='compressor\|slot.mapping\|mooncake\|indexcache\|dsa.cp\|dspark' \
  --date=short --format='%ad %h %s'
git show --stat <sha>
git show <sha> -- <code-path> <test-path>
git tag --contains <sha>
git branch -r --contains <sha>
git log <ref> -S '实际的开关、函数或注册名' -- <relevant-path>
git log <ref> -G '变化中的调用或形状表达式' -- <relevant-path>
git grep -n '实际的开关、函数或注册名' <ref> -- vllm_ascend tests
```

- 对 release、mainline、cherry-pick/backport、共享基建分别标记。`git log --follow -- <file>` 适合跟单文件改名；从符号和测试 YAML 补全跨文件重构。沿 `setup.py`/插件 → registry → 当前 runner → dispatch → CANN/Triton/AscendC → 测试配置找真实开关和 fallback。
- 向后追 `revert`、accuracy、NaN、OOM、hang、fallback、`graph`、`prefix`、`padding`、`transfer`；也检查对应 PR 的后续引用、nightly 配置与代码生效条件。把相关上游 vLLM 和 CANN 版本记到结论。比较当前部署 checkout 与历史 SHA，确认调用点、默认值与硬件约束是否漂移。
- 优化横跨通用模块，标题里可能没有模型名。按热点 op、缓存层级、collective、引擎阶段和代码路径补检索。关注 B/S 长度、dtype、上下文并行、图 bucket、空 rank、Spec/MTP、PP 或 P/D 等交叉条件。

## 留下证据卡片

记录 **负载与信号 → 根因 → 改动 → 门槛/回退 → 证据**。给出 PR、SHA 和复现需要的模型/量化/芯片/拓扑、真实启动配置、长度/并发/缓存、统计口径。PR 精度和性能的测试环境可能分别来自不同候选或不同 rebase，应对齐 SHA。

| 证据 | 可以支持的范围 |
| --- | --- |
| 差异或源码 | 机制、开关、代码路径、测试范围。 |
| trace 或算子微基准 | 特定 shape/窗口的热点、开始等待、调用数或单 op 时延。 |
| 作者端到端对照 | 相同负载和条件下报告的 SLO、吞吐、内存或精度变化。历史基线、缺少方差、配置同时变化或只测旧候选时标明边界。 |
| 在当前环境复现 | 可比较的当前结果，保留 workload、日志和复跑配置。 |

完整性标准是所选模型与版本范围内可追溯的阶段、执行层和主要限制。用空白证据标记未知路径。避免把同一优化的多个 backport 计为独立收益，也避免将每项历史收益相加。
