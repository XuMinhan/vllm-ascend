---
name: vllm-ascend-perf
description: Analyze and optimize new or existing vLLM-Ascend model serving on Ascend NPUs using source code, launch configs, benchmarks, or torch_npu/msprof/service profiling. Trace the live path, diagnose prefill/decode bottlenecks, mine relevant vllm-ascend commits, and design or validate changes against latency, throughput, memory, and accuracy constraints. 用于昇腾新模型 Day 0 接入后的性能摸底、火焰图与 profiling 归因、算子和分布式优化、服务压测与性能回归。
---

# vLLM‑Ascend 性能优化

把用户的性能目标变成可验证的优化决策。先拿到一条可运行、精度可比的基线，再依据目标负载的关键路径选择改动。发掘上游方案时，以问题机制和适用条件匹配新模型。

## 从现有证据开始

1. **确定目标和约束。** 摘出模型及权重版本、Ascend 芯片/卡数/网络拓扑、vLLM 与 vLLM‑Ascend SHA、CANN/torch_npu/驱动、量化、实际生效配置、输入输出长度、并发或 QPS、前缀命中与 SLO。先利用现有代码、日志和附件。目标缺省时，用用户的代表流量给出可逆假设，并同时列出首字、逐 token 和吞吐的取舍。
2. **只有代码或启动配置。** 从模型注册和 checkpoint `config.json` 找真实 `forward`，沿 scheduler → 当前 runner → attention/MoE/量化 dispatch → op 注册与回退核对模型结构、shape/dtype/layout 和芯片门槛。标记每步每层重复工作、`.item()`/`.tolist()`/CPU 拷贝、collective、padding/图 bucket 与 cache state。给出有文件行号的候选、反证和最小采样计划。
3. **只有 profiling。** 先辨认格式、单位、时钟域、采集窗口、rank/设备、P/D 角色和请求阶段。使用 request → scheduler step → host enqueue → device stream/HCCL 的可验证关联。只有聚合表时报告热点和待验证原因。源码或配置缺失时用 trace 确认观测边界，再给最小补证。见 [Profiling 归因与 A/B](references/profiling-and-ab.md)。
4. **代码与 profiling 都有。** 将关键窗口映射到实际进入的函数、kernel、collective、cache 或同步点。对图命中、算子回退、DP/EP rank 偏斜、P/D 耗时，以及开关组合做实证。服务日志、算子名、图 capture/replay 和计数器共同确定实际执行路径。

## 从瓶颈到变更

1. **量化关键路径。** 拆出排队、prefill、KV 准备或传输、decode、发送等部分。通信与计算重叠时查看暴露在关键路径上的等待。多 rank 比同一迭代的最慢 rank 和中位 rank。判断限制来自重复计算、内存或搬运、低并行度、CPU 派发、同步、跨卡通信、批处理还是容量。先用一个低成本反证排除第二可能原因。
2. **按目标负载选路线。** 使用 [优化路径图](references/optimization-map.md) 从信号定位改动和验证。先删掉可证明的冗余工作，再考虑搬运和同步、布局和并行拓扑、kernel 专门化、调参。按可消除的暴露时间、用户流量占比、精度/内存风险和改动成本排序。估计只针对对应负载；缺少可靠数据时用高/中/低证据信心和可证伪假设。
3. **在历史中找同类路径。** 用 [历史挖掘配方](references/mine-history.md) 检索模型、算子、dispatch/fallback、SDK 与测试。先看 diff 和调用点，再核对 PR 数据、后续修正、回退和当前分支。阅读 [DeepSeek‑V4‑Flash Day 0 演进](references/deepseek-v4-flash.md) 里的实际例子。历史收益用于选择实验，当前收益由当前负载复测决定。
4. **逐项验证，再组合。** 在授权的开发和测试环境里实施最小可回退改动，比较同负载单变量 A/B，覆盖正确性、尾延迟和峰值内存。量化/稀疏复用看任务精度与长上下文，异步/分布式改动看 ordering、空 rank、padding、邻界 cache 与并发状态。确认单项效果后重测组合，记录新瓶颈。测量步骤与停止条件见 [Profiling 归因与 A/B](references/profiling-and-ab.md)。

## 交付

以当前目标和最值得做的改动开头。每个优先项给出阶段及适用 shape、观测证据、实际执行路径、最小改动、通过标准和复跑方法。明确引用上游记录、当前机器测量、代码推断和未验证假设的证据层级。附带适用版本和回退条件。对用户要求实施的改动，交付可运行的修改与实际验证结果。缺少执行资源时，交付可执行的实验和可判定阈值，并标注待测项。
