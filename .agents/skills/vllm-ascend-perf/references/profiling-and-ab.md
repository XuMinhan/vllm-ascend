# Ascend profiling 归因与 A/B

## 1. 识别输入与采集窗口

| 输入 | 先看 | 可得信息 |
| --- | --- | --- |
| `ASCEND_PROFILER_OUTPUT/trace_view.json` | rank、step、host thread、NPU task/stream、HCCL、flow 或 correlation 字段 | 同一时钟域中的事件顺序和重叠。联读 `kernel_details.csv`、`operator_details.csv` 获取 op/shape 等信息，用 `op_statistic.csv` 做计数和耗时初筛。 |
| msprof `PROF_*` 或已导出内容 | `msprof_*.json`、`op_summary_*.csv`、`op_statistic_*.csv` | JSON 看时间线，summary 看 shape/PMU，statistic 看聚合。原始目录用兼容采集版本的 msprof 导出，并记录采集项。 |
| MS Service Profiler | `chrome_tracing.json`、`request.csv`、`batch.csv`、`kvcache.csv`、`profiler.db` 中实际存在的字段 | 追踪请求、调度、模型执行、KV、传输。用服务时间线定位 P/D 角色和慢请求，再用 NPU trace 缩小到 op/stream。 |
| 仅 benchmark JSON、CSV 或 Prometheus 导出 | schema、统计口径、样本量、时间窗、单位、是否包含 warmup/失败请求 | 性能现象、负载和回归范围。需补运行日志或 trace 来断言某个 op 或同步点是原因。 |

有关产物与采集入口见 [torch_npu nightly profiling](https://docs.vllm.ai/projects/ascend/en/main/developer_guide/contribution/nightly_ci_test.html)、[Ascend 服务 profiling](https://github.com/vllm-project/vllm-ascend/blob/0100800244595a0f0ed41e4c92f61de337532512/docs/source/developer_guide/performance_and_debug/service_profiling_guide.md)、[MindStudio msprof](https://www.hiascend.com/en-sg/document/detail/en/mindstudio/2600/TITools/msProf/docs/en/getting_started/quick_start.md)。

- `*_ascend_pt` 原始 torch_npu 数据仅在兼容环境下离线解析，例如 `torch_npu.profiler.profiler.analyse(...)`。使用用户已有配置对应的 profiler 启停方式和字段。CSV 按表头确认 `ns`、`us`、`ms` 等单位，避免按文件名猜测。
- 有采集资源时，预热到图 replay、JIT、连接池和缓存达到目标状态。取一个短稳态窗和一个异常或 P99 窗，保留每个相关 rank 的同一批工作。P/D 分离各采 P、D 和协同代理。重型 stack/PMU 与常规压测分开。跨 host/rank 对齐用请求 ID、step、collective 序号或已证实的时钟同步，避免直接减去两个本地时钟值。
- 带宽或利用率依赖具体 PMU 可用性。操作数 shape、dtype、layout、重复次数和内存字节常能先缩小范围。缺少采样项时给出能验证假设的最小新增采集。

### 可选 Chrome trace 初筛

随附 `scripts/trace_triage.py` 用于已导出的 Chrome JSON/JSON.GZ。示例从 skill 根目录执行，PID:TID 和微秒窗需替换为数据里的值。

```bash
python3 scripts/trace_triage.py /path/to/trace_view.json.gz
python3 scripts/trace_triage.py /path/to/trace_view.json.gz \
  --track 80:2 --track 90:2 --start-us 40000 --end-us 86000 --top 12
```

脚本只分析带正时长的 `ph=X`，默认上限 64 MiB 解压数据；未给时间窗时包含全段采集。分别报告每 track 的时长和与区间并集。使用 Perfetto 或兼容的 profiling 工具核对 event flow、设备/host task、通信等待和请求关联。超大文件优先导出目标窗口或使用支持高效查询的工具。

## 2. 建立归因链

1. **先定位请求。** TTFT 可能包含代理、请求排队、prefill、KV transfer 和首个 decode/发送。TPOT 是每请求生成阶段的平均摊销，ITL 是客户端相邻输出间隔，MTP/DSpark 因多个 token 一次输出而使两组分布不同。记录 benchmark 的准确定义与对单 token 请求的处理。 [vLLM bench 指标](https://docs.vllm.ai/en/stable/benchmarking/cli/)
2. **再定位阶段和迭代。** 标出纯 prefill、纯 decode、mixed/chunked prefill、draft/verify、cache hit/miss、图 capture/replay 或 eager。与实际运行 token、请求数、图 padding 数和 HBM/队列状态对应。
3. **找同步与最慢 rank。** 找 host enqueue 之前的准备或等待、设备 stream 依赖、等待数据/collective 的暴露空档。使用同一 rank 同一窗口的事件区间并集估计所选事件覆盖。多 stream 和多 rank 的 kernel 时长求和用于热点统计。请求/step 的 wall time 依据对齐时钟和因果边。一个慢 collective 也可能消耗在等待上游慢 rank，先比较 rank 到达时间、消息大小、专家负荷和实际通信时间。
4. **测最小反证。** 例如同一 decode shape 对比 eager/有效 graph；同步型 metadata 对比同一结果的 device 路径；高 HCCL 时间对比固定拓扑下均匀/原始 expert tokens（均匀路由限诊断）；前缀场景对比 cold、同前缀本地 hit、外部池 hit 和不相交前缀。kernel 峰值会随 shape/stride 和芯片变化，测交叉点。
5. **估计上限。** 若单一阶段占独立且串行的暴露比例 `f`，该阶段提速 `s` 倍时，全链路上限估计为 `1/(1-f+f/s)`。队列、批大小、重叠、瓶颈迁移或多级故障会改变这一估计。记录静态估算口径与测量的不确定性。

### 算出还有多少空间

从实际 rank 和 shape 出发给一个理想时间下界。单次矩阵乘近似取 `2*M*N*K`，访存量分开估算权重、激活、KV、scale、读写与格式转换，对复用数据标明假定的命中层级。分别除以同芯片、dtype 与尺寸下实测可持续算力或带宽。理想重叠用两者的 `max`，存在顺序依赖时按依赖累加。使用同拓扑与消息量的 collective 微基准估计通信下界，并对照真实 rank 到达时间与暴露等待。再查设备 trace 距离下界的倍率，决定优先做幅宽/tiling、删搬运/重复工作、提并行度还是改投放方式。

可比较的 spec 指标是有效输出 tokens / 走完 target+draft+verification 的 wall time，并伴随每步接受数、实际请求槽占用和回退。容量收益用每 NPU 的可用 KV blocks、每请求真实 block 数和抢占来验证。分资源对比用同预算的 SLO goodput 或按 NPU 归一化，并保留整机吞吐和尾延迟。

## 3. 公平 A/B 与退出条件

- 固化模型/权重、tokenizer、部署镜像和 SHA、设备拓扑、启动命令、seed、采样参数、请求 trace、预热和测量窗；调拓扑时记录等资源或 tok/s/NPU，随负载重新测 P/D 排队和缓存。对照与候选都从一致的冷或热状态开始。可配对重复时默认至少三组，交错顺序并保存原始结果；样本量和方差决定能否主张小幅收益或 P99 变化。
- 最小场景覆盖低并发（常用 C1）、目标 QPS/并发和逼近饱和的区间，再取关键长度桶。按实际业务增加长 prefill、长 decode、mixed、P/D、cold/warm prefix 和突发流量。区分固定到达率和闭环并发，记录计划速率、实际发送/完成速率、队列、drain 窗和真实输出长度。使用 server batch 和每 engine 占用检查压测客户端是否喂饱。采样用于归因，正式对照关闭 profiler。
- 记录 TTFT/TPOT/ITL/E2E 的 p50、p95、p99，输入/输出吞吐、通过 SLO 的 req/s（goodput）及分母、峰值内存和 KV preemption、错误/OOM/超时。spec 另记每步接受数、接受率的定义、草稿/验证/target 开销和 graph fallback。P/D 另记每侧占用、handoff 延迟/bytes、传输失败/重算。冷启动优化独立报告下载、读取、重排、缓存初始化、图捕获和可用时间。
- 等价路径核对 token/logit 或 op reference、状态和 cache replay；量化与近似算法测任务精度、长上下文检索及用户关心的采样分布，先定退化阈值。覆盖空/极小/极大 batch、图 bucket 边界、混批、cache hit、多 rank 与错误回退中受影响的情况。保留随机一致性要求与允许的数值偏差。
- **接受条件** 取用户 SLO、精度和资源约束。缺省以目标工作负载的统计可分辨提升为候选门槛，报告尾延迟或其他负载的 Pareto 权衡，组合开启后再跑一次同口径门禁。新瓶颈的预计收益小于误差或成本时，交付当前最优已验证配置、适用区间和下一次复测触发条件。

### 一条可复跑的起始压测

用目标部署版本的 `vllm bench serve --help` 核对选项。下例针对已启动的授权测试服务，用合成输入固定长度和到达率扫首字与 decode，`served-id`、tokenizer 路径、端口、长度、到达率和并发换为目标场景。保留同一 seed，仅在切换对照实例时改目标地址及结果目录。生产流量的 prompt 长度分布、真实前缀与到达模式另外复跑。

```bash
vllm bench serve --backend openai-chat --endpoint /v1/chat/completions \
  --port 8000 --model served-id \
  --tokenizer /path/to/tokenizer --dataset-name random \
  --random-input-len 4096 --random-output-len 256 --random-range-ratio 0 \
  --num-prompts 256 --seed 42 --request-rate 8 --max-concurrency 32 \
  --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,95,99 \
  --save-result --result-dir /path/to/baseline-results
```

检查实际 input/output tokens 和成功请求计数。需要严格固定生成长度时可在服务支持时为该合成压测加 `--ignore-eos`，业务对照按业务结束条件。重复次数和请求数依据预期差异与尾分位稳定性选取。 [Ascend 基准指南](https://docs.vllm.ai/projects/ascend/en/latest/developer_guide/performance_and_debug/performance_benchmark.html) · [vLLM bench 指标和选项](https://docs.vllm.ai/en/stable/benchmarking/cli/)

可按以下字段留下可复跑记录。

```text
目标与 SLO | baseline/candidate SHA、权重、硬件和拓扑 | 负载/采样/缓存状态
可观察信号 → 文件/事件/rank/step → 关键路径原因 → 单变量改动/回退开关
绝对值/差值/重复波动/样本数 | 正确性 | 尾延迟/显存/错误 | 批大小或有效分支
结论与信心 | 换负载/版本的失效条件 | 复跑命令和待补证据
```
