# vLLM-Ascend 性能优化决策图谱

按请求阶段定位瓶颈，再用对应小节选实验。每项先确认目标分支、模型架构、设备、数据类型、形状和部署模式，然后检查当前代码是否已包含该优化。PR 中的数字属于其验证环境，引用时保留测量层级、工作负载和已知取舍。这里的决策图谱覆盖主要推理路径，遇到新架构时沿相同的数据流继续补充。 [官方性能测试方法](https://docs.vllm.ai/projects/ascend/en/latest/developer_guide/performance_and_debug/performance_benchmark.html)

## 先判断时间花在哪里

| 现象 | 先取的证据 | 优先阅读 |
| --- | --- | --- |
| 冷前缀 TTFT 随输入长度快速增长 | 同并发下的输入长度扫描、prefill 步、Attention/MLP 时间和峰值 HBM | Prefill、算子、并行 |
| 热前缀 TTFT 未降或请求停住 | 对齐实际块大小、缓存命中 token、排队、预填充补算和 KV 传输时间 | KV、调度、P/D |
| 低并发 TPOT 高且设备时间线有空洞 | 步级 CPU/NPU 时间线、发射、同步、图命中、临界流和采样时间 | Host、图、采样 |
| TPOT 随上下文增长，算子集中在 Attention | 有效 KV 长度、每 token 的 KV 读取量、分 rank HBM 和长上下文算子时间 | Decode、KV、DCP |
| 高并发吞吐提早饱和，P99 ITL 随之上升 | 最大 rank 时延、专家 token 分布、HCCL、显存水位、抢占和批大小 | MoE、并行、调度 |
| 多模态比同档纯文本慢 | 解码/resize/归一化、encoder、媒体 token 数、encoder cache、P/D 排队 | 多模态、服务入口 |
| 重启慢或首个形状明显更慢 | 分别计时加载、权重转换、编译、图捕获、首个请求、常驻/峰值内存 | 初始化、图编译 |

多流算子可能重叠。先在每个 rank 找关键依赖和等待，再在 rank 之间看最慢者，避免把所有算子 duration 的和当作请求耗时。独立计量客户端、框架、设备和网络时间。P/D 分离要分别采到 P、D 与代理的事件。跨机时间戳用已同步时钟或请求 ID、传输 ID 对齐。 [Ascend 服务 profiling 指南](https://docs.vllm.ai/projects/ascend/en/latest/developer_guide/performance_and_debug/service_profiling_guide.html)

代码审查时，沿一次实际请求走到生效的实现。以下路径以历史快照 `0100800244595a0f0ed41e4c92f61de337532512` 为索引，目标 checkout 优先。

1. 从模型 `config.json`、checkpoint 量化配置、registry 和实际模块定出 attention 类型、层数、专家数/top-k、KV head、权重/激活/KV 精度及可用的 draft。再看 worker 最终选中的 runner。 [官方模型适配 Skill](https://github.com/vllm-project/vllm-ascend/blob/0100800244595a0f0ed41e4c92f61de337532512/.agents/skills/vllm-ascend-model-adapter/SKILL.md)
2. 从 `vllm_ascend/attention` 与 `vllm_ascend/worker/v2` 跟请求 metadata、分块和 graph buffer，列出长上下文与小 batch 下每步的实际形状。 [Attention 源码](https://github.com/vllm-project/vllm-ascend/tree/0100800244595a0f0ed41e4c92f61de337532512/vllm_ascend/attention) [Model Runner V2 源码](https://github.com/vllm-project/vllm-ascend/tree/0100800244595a0f0ed41e4c92f61de337532512/vllm_ascend/worker/v2)
3. 从 `vllm_ascend/ops`、`csrc` 和 `vllm_ascend/compilation` 追算子分派、layout copy、quant/dequant、图融合与 fallback。按设备、dtype、张量维度、阶段逐个核对门槛。 [算子源码](https://github.com/vllm-project/vllm-ascend/tree/0100800244595a0f0ed41e4c92f61de337532512/vllm_ascend/ops) [编译源码](https://github.com/vllm-project/vllm-ascend/tree/0100800244595a0f0ed41e4c92f61de337532512/vllm_ascend/compilation)
4. 从 `vllm_ascend/distributed` 追 collective、P/D connector 和分片所有权。把 rank 的主机、NUMA 和物理链路补入拓扑，再评估传输和负载均衡。 [分布式源码](https://github.com/vllm-project/vllm-ascend/tree/0100800244595a0f0ed41e4c92f61de337532512/vllm_ascend/distributed)

## Prefill 和 Decode

| 证据或代码切入点 | 实验 | 适用条件与验收 | 历史案例 |
| --- | --- | --- | --- |
| 长 prompt 时 Attention 或投影放大，多个切片重复算同一子集 | 先用 visibility mask/offset 推导实际工作，缩小 Q/KV 投影、扫描或 attention 范围，将重复 mask/nomask 路径合并 | 检查头尾不对齐、空切片、分块边界、变长批、因果 mask。测实际参与 token、TTFT 和算子时间 | MLA PCP 仅投影 tail 可见 KV，A2 TP8+PCP2、8K 输入 TTFT 620→580 ms。 [#8787](https://github.com/vllm-project/vllm-ascend/pull/8787) |
| Decode Attention 吃 HBM 带宽，单 token 读大量上下文，分页或布局转换紧邻 Attention | 逐形状比较原生 paged/fused/flash 路径，复用预计算页地址，优化页布局。长上下文再评估 KV 低精度和 DCP | 按 MHA/GQA/MLA/DSA 与实际 KV layout、芯片和图模式验证。扫上下文长度、并发、非整页尾部和滑窗 | A2/A3 切换适用的 Attention 调用到 `_npu_flash_attention_unpad`。 [#8671](https://github.com/vllm-project/vllm-ascend/pull/8671) |
| Mamba/GDN/KDA 与 Attention 混合，多个 KV 组反复生成相同布局 | 按 cache spec 与 builder 类型重用请求级元数据，每组单独绑定物理状态并批量写入图 buffer | checkpoint、滑窗、真实/补齐 token、spec reject 和地址变化都需验证。逻辑布局可复用时仍需更新物理页 | Qwen3.5-9B BF16，A3 全图、DFlash7、16K/256，完整 GDN build 816→34，单并发 TPOT 5.787→3.829 ms。 [#20345](https://github.com/vllm-project/vllm-ascend/pull/20345) |
| MoE / 稀疏 Attention 核心工作量已收紧，短 workload 主要耗在额外 Fill、cast、重复索引或输出 copy | 用可见长度代替无效候选区初始化，直接写调用方已分配的输出，移除一元素列表的 foreach 路径 | 证明无效位置不会被读，核对 out buffer dtype、stride、alias、bias、归约和 fallback。测总步时间 | Kimi-K3.1 的 A3 Decode 移除多处冗余工作。 [#22346](https://github.com/vllm-project/vllm-ascend/pull/22346) |

## Host、图执行和重叠

| 证据或代码切入点 | 实验 | 适用条件与验收 | 历史案例 |
| --- | --- | --- | --- |
| 大量小 kernel 前设备空转，CPU 发射或 Python 调度占据步间间隙 | 用 eager 记录参考，试合适的 PIECEWISE、FULL_DECODE_ONLY 或 FULL_AND_PIECEWISE 路径，以请求直方图和算子形状台阶选 capture buckets | 检查捕获命中、填充开销、捕获/常驻内存、冷启动、未覆盖及动态图形状。使用当前版本实际支持的模式名 | Qwen3-MoE 全 DP 的 `_npu_paged_attention` 存在形状退化，默认桶改为 `[1,2,5,10,15,16,…]`。依据目标硬件和负载重新扫桶。 [主线 #4199](https://github.com/vllm-project/vllm-ascend/pull/4199) [开发分支 #4205](https://github.com/vllm-project/vllm-ascend/pull/4205) [Graph Mode](https://docs.vllm.ai/projects/ascend/en/latest/user_guide/feature_guide/graph_mode.html) |
| `.item()`、`.tolist()`、隐式 D2H、`.synchronize()` 和 CPU fallback 卡住下一个 launch | 在设备端生成/消费元数据，显式传入输出长度。确需 Host 时用 pinned buffer、异步拷贝和消费前 event。向前发射独立 kernel | 分离每个 in-flight buffer 的生命周期，测试 empty、图回放和数据依赖。确认等待移出关键路径且结果逐项一致 | All2AllV dispatch 避免两处 host 阻塞，A3 上 Qwen3.8-Flash-Next W4A8 Host dispatch −7.9%，8K prefill TTFT −0.63%。 [#21907](https://github.com/vllm-project/vllm-ascend/pull/21907) |
| Indexer、compressor、Q 投影或通信在相邻阶段串行，且有数据独立性 | 用独立流重叠向量/Cube、计算/通信或交叠下一层 KV 与本层计算，只用必要的事件保序 | 比较关键路径缩短量和新增资源争用，分别测小 shape、多 rank、纯 prefill 或混合批。检查 buffer fence | DeepSeek-V4 分别合入 DSA compressor、indexer、MLA prolog CV 并行和纯 prefill 计算通信重叠。 [#9450](https://github.com/vllm-project/vllm-ascend/pull/9450) [#9441](https://github.com/vllm-project/vllm-ascend/pull/9441) [#9433](https://github.com/vllm-project/vllm-ascend/pull/9433) [#9504](https://github.com/vllm-project/vllm-ascend/pull/9504) |
| 构图模式已有收益，短 prefill 仍被 launch 或图分段间隙占据 | 编译覆盖实际 prefill capture shape，比较 static kernel 和 SuperKernel。单独测冷编译 | 测预热耗时、形状覆盖、峰值内存、稳定态和正确性。按实际进程寿命核算收益 | DeepSeek 系列 W4A8 MoE 16×910B，输入 1024/8192 token 的 P50 TTFT 分别为 155→140 和 812→779 ms，首轮编译约 25 分钟。 [#21921](https://github.com/vllm-project/vllm-ascend/pull/21921) |

形状包括有效 token 数、填充 token 数、每 rank token 数、KV 上下文长度和 dtype。eager、图回放和算子微基准应记录各自的形状。优先按 线上形状桶 的频率分配采样，再单独复测阈值两侧、空批及最坏场景。

## 算子和访存

| 证据或代码切入点 | 实验 | 适用条件与验收 | 历史案例 |
| --- | --- | --- | --- |
| 长串相邻的 norm、cast、RoPE、Gating、quant、write-cache 或 matmul/collective | 先找等价原生算子和图 pass，再评估 Triton Ascend、AscendC 或 SuperKernel。尽量让中间结果留在核内 | 查张量布局、scale 和累加精度。用真实形状微基准、精度对比、图 capture/replay，再看端到端 A/B | `Matmul → AllReduce → Add → RMSNorm` 加入 `npugraph_ex` 融合。 [#6006](https://github.com/vllm-project/vllm-ascend/pull/6006) |
| AIV scalar 管线占用高，向量空闲，耗时对字节数变化不敏感 | 用实际核数设 program 数，连续分配工作，跨 tile 摊薄重复元数据与调度。按 batch 和 shape 找交叉点 | 取 `kernel_details.csv` 的 pipe 指标和 `op_statistic.csv`，用字节量对照排查带宽假设。核对 tail mask | GLM-5.3 W8A8 A2 penalties 的代表形状 `[8,154880]`，304→48 programs，92.10→46.58 µs，设备总时间占比 1.715%→0.907%。 [#18613](https://github.com/vllm-project/vllm-ascend/pull/18613) |
| 算子在短/长 shape 下性能曲线分叉，Cube 或 Vector 核利用率不对称 | 调整 tile 与并行单位，按形状做有门槛的原生算子分派。检查 MTE/HBM、尾块、对齐、NZ/ND、重复 transpose/contiguous | 扫真实代表形状和门槛两侧，验证 graph/版本 fallback，以及跨芯片形状界限 | DeepSeek-V4.1 的 950 TP1 replicated BF16 LMHead 针对 192/256 行分派 DeepGEMM。合入时模型/NPU 性能待测。 [#24480](https://github.com/vllm-project/vllm-ascend/pull/24480) |
| 采样、logprob、grammar 或 reject 路径在小模型或约束解码下成为瓶颈 | 合并词表 pass，规避离散 masked store 的同步，保留上游采样语义 | 对禁词、全 mask、空批、边缘 token、rank、logprob 容差和用户采样选项做验证。记录采样启用率 | Qwen3-4B 的所选 token logprob 在线归一化，A2 九组算子形状减少 6.7–22.8%。模型批耗时约 0.860→0.854 s。 [#21188](https://github.com/vllm-project/vllm-ascend/pull/21188) [Grammar bitmask #20312](https://github.com/vllm-project/vllm-ascend/pull/20312) |

## 数值格式、精度和布局

| 证据或代码切入点 | 实验 | 适用条件与验收 | 历史案例 |
| --- | --- | --- | --- |
| 权重读带宽、KV 容量或传输字节主导 | 按热点分别评估权重量化、激活量化、KV 量化和传输量化。验证设备、checkpoint 和运行时是否共同支持该路径 | 检查 checkpoint 产物、累加精度、scale 粒度/布局、TP 分片、真实量化命中、回退和误差。比较载入峰值、decode/长序列和任务质量 | DeepSeek-V3.2/GLM5 W8A8C8 的 #7029 首版以 P/D 混部为主，并记录可能回退，随后因 recompute scheduler 不兼容被回退。 [#7029](https://github.com/vllm-project/vllm-ascend/pull/7029) [#7288](https://github.com/vllm-project/vllm-ascend/pull/7288) |
| 大 payload 的 AllGather 或 AllReduce 阻塞，quant/dequant 紧邻传输 | 在发送端量化或选择适合量化格式的融合 collective，按 TP 和字节量测盈亏门槛 | 含 scale 额外 payload 与小消息启动开销，测串联 collective 与实测 TTFT。分别核对芯片、网络拓扑和精度 | W8A8 在 PCP AllGather 前量化。A2 910B3 的 INT8 AllReduce 对 TP2/4/8 采用 16/32/60 MiB 门槛，TP8 50 MiB TTFT 约持平，60 MiB 降 1.89%。 [#22230](https://github.com/vllm-project/vllm-ascend/pull/22230) [#22085](https://github.com/vllm-project/vllm-ascend/pull/22085) |

## MoE、并行切分和拓扑

| 证据或代码切入点 | 实验 | 适用条件与验收 | 历史案例 |
| --- | --- | --- | --- |
| rank 之间 GroupedMatmul 占用差异大，Combine 等最后一个 rank。补齐 token 或热点专家集中 | 先屏蔽 padding 和重复 token，再考虑专家重排、冗余副本、静态/动态 EPLB、dispatch/combine 融合 | 同时记录实际专家 token 的 max/median、映射开销、冗余权重、通信尾延迟和端到端。包含 replay 更新、空 rank、专家变化 | Kimi-K3 FULL graph 的一个 rank 因补齐 token 集中，GroupedMatmul 491 µs，其他约 330 µs，修复在 replay 前刷新有效行。 [#20242](https://github.com/vllm-project/vllm-ascend/pull/20242) |
| 主路已均衡但 EPLB 的 expert map/record 小算子每层重复 | 按实际 assignment 数动态选 tile，跨多个核处理大专家集合，限制不必要的 JIT 变体 | 看 TTFT 和 ITL 分位数。同时做关闭/静态/动态对照、startup 和回放覆盖 | DeepSeek-V4.1-Flash W8A8 A3，动态 EPLB 的 GSM8K 输出吞吐 +7.36%，TTFT P95 +5.15%。补丁经历回退和重新合入。 [#17579](https://github.com/vllm-project/vllm-ascend/pull/17579) [#23274](https://github.com/vllm-project/vllm-ascend/pull/23274) [#23316](https://github.com/vllm-project/vllm-ascend/pull/23316) |
| EP token traffic、低效 TP AllReduce 或 TP 下重复权重挤占 KV | 按实际链接和各层维度扫描 TP/DP/EP/PP、Sequence Parallel、模块级 TP。沿 token/hidden 的归属优化 AG/RS，比较 AllGather、All2AllV、MC2 及可用融合路径 | 记录每层 bytes 和慢 rank，验证 TP/DP 组整除、每个 rank 参与顺序、idle rank、shared expert 和 routing。固定设备预算或分别报告扩容收益 | 共享专家改为 DP 后，O projection AllReduce 可换 ReduceScatter，AllGather 后移。Kimi-K3.1 用 DP 轴的子组对选定投影、共享专家做独立 TP。 [v0.9.1-dev #1802](https://github.com/vllm-project/vllm-ascend/pull/1802) [#21624](https://github.com/vllm-project/vllm-ascend/pull/21624) |
| 长 context 受单卡 attention 或 KV 复制限制，短请求启用 PCP 后反而重复计算 | Prefill 测 PCP，Decode 测 DCP。在各 rank 尽可能平衡切片，检查 gather、重排、恢复和 collective 次数。独立扫短长输入 | 测跨 rank 临界路径、剩余可用 HBM 和端到端，检查最后空分片、状态归属、padding、MTP 及图约束 | Kimi-K3.1 PCP8/DCP8，短输入尾部切分改进减少复制。特定 24,576 batched-token 配置下 CANN planner 估算每 rank 少预留约 7.68 GiB。 [#22983](https://github.com/vllm-project/vllm-ascend/pull/22983) |
| 临时缓冲随 TP 或 context 超线性扩大，挤走 KV 容量 | 缩小工作区、按块复用、建立按需 carve-out。显存预算拆为 weights/KV/graph arena/workspace/通信 | 比较峰值和常驻内存、无新分配的热路径、最偏斜 rank 的通信次数和吞吐 | GLM-5.3-Flash 的 KPool TP 交换常驻 workspace 按块从 O(TP×N) 降到 O(N)，TP8 此 workspace −87.5%。 [#23865](https://github.com/vllm-project/vllm-ascend/pull/23865) |

并行方案按目标版本核对支持矩阵。例如历史快照的设计文档已记录移除 GQA DCP，MLA 和 SFA 可继续使用 DCP。少数旧 PR 与教程反映的是当时的组合。 [Context Parallel 设计](https://github.com/vllm-project/vllm-ascend/blob/0100800244595a0f0ed41e4c92f61de337532512/docs/source/developer_guide/Design_Documents/context_parallel.md)

## KV、前缀复用和 P/D 解耦

| 证据或代码切入点 | 实验 | 适用条件与验收 | 历史案例 |
| --- | --- | --- | --- |
| 热前缀命中率随版本或 prompt 变化，APC 未转化为 TTFT | 查 startup 实际 block size 和每请求命中 token，测试同前缀、错位、不同前缀和冷写/热读。据复用频率选本地 APC 或跨实例 pool | 记录可见 cache group、引擎本地/外部命中和缓存 TTL。按命中 token 数配对，检查模型/量化/布局与复用键 | Qwen3.8-27B 的 hybrid block size 1536→896，prefix-1546 工作负载命中率 99.4%→58.0%。Qwen3.8 KV pool 的 A/B 隔离本地和外部命中。 [#24714](https://github.com/vllm-project/vllm-ascend/pull/24714) [#24503](https://github.com/vllm-project/vllm-ascend/pull/24503) |
| HBM KV 触顶或长上下文稀疏命中仍加载大量页 | 对比 KV 量化、本地页管理、Host/远端分层、按层 prefetch/save 和只取候选页。延后等待至消费或 buffer 复用前 | 量化实际 PCIe/RoCE/片间带宽、extra D2H、命中和尾延迟。验证租约、复用 fence、写入完成、cache 回退和并发 | Mooncake/AscendStore 把按层保存等待移到复用 fence 并保留相关路径的 forward 末等待。 [#24768](https://github.com/vllm-project/vllm-ascend/pull/24768) [HiSparse 指南](https://docs.vllm.ai/projects/ascend/en/latest/user_guide/feature_guide/hisparse.html) |
| Prefill 影响 Decode ITL，或两阶段适合不同 TP/DP 与设备数量 | 比较同预算下的混部、轻量分块调度与 P/D 分离，扫描 P 与 D 的配比，逐层推送并与模型计算重叠 | 分拆 P/D/代理的 queue 与 service 时间，锁定缓存命中。检查 KV layout、TP/PCP/DCP 映射、握手、回压和超时 | 异构 TP 的 GQA KV 转换从每层三次调用融合为一个 AscendC 算子，910C UT 7→0.24 ms，Qwen3-235B 128 请求 TTFT 1480→1368 ms。 [#6366](https://github.com/vllm-project/vllm-ascend/pull/6366) |
| 传输 CPU 忙，带宽吃不满，层间反复计算缓存地址或等待元数据 | 合并连续物理 range、批量传输 uint64 地址数组、复用 group 映射、为元数据建立异步连接复用 | 用有碎片的页表、跨 rank、SWA、长前缀和高并发复测。检验地址精度、对端版本兼容、重试及并发 slot | Mooncake V2 把兼容层 block 映射和 offset 复用，去除 32 个 metaserver 等待线程的上限。 [#24305](https://github.com/vllm-project/vllm-ascend/pull/24305) |

## 投机解码和调度

| 证据或代码切入点 | 实验 | 适用条件与验收 | 历史案例 |
| --- | --- | --- | --- |
| Decode 内存或发射瓶颈突出，候选命中率有潜力 | 对比 no-spec、MTP、EAGLE/DFlash/DFlash2/DSpark 或其他可用 drafter。扫描候选深度，合并草稿图、重用 metadata，按接受率动态分配验证预算 | 同时测接受长度/率、draft 与 verify 耗时、吞吐/TPOT、图桶覆盖、KV 或 recurrent state。用 greedy token 等价或采样/评测指标验收 | DeepSeek-V4.1-Flash DSpark 首轮 eager 吞吐 254.32→275.49 tok/s，FULL graph 259.32→248.64 tok/s，显示策略与执行模式有交互。 [#21137](https://github.com/vllm-project/vllm-ascend/pull/21137) |
| 流量的 prompt 长度分布倾斜，长 prefill 造成排队或 decode 抖动 | 扫 `max_num_batched_tokens`、`max_num_seqs`、chunked prefill、异步调度、短请求优先、队列老化和 KV admission | 按短中长请求分别报 P50/P99 TTFT、ITL、goodput 与最长等待。测试持续负载、前缀命中、抢占、优先级和资源耗尽恢复 | ShortRequestFirst 降低 prefill 队首阻塞，可为长请求设置老化。异步长前缀命中借实际物理块修复 admission 停滞。 [#11576](https://github.com/vllm-project/vllm-ascend/pull/11576) [#21107](https://github.com/vllm-project/vllm-ascend/pull/21107) |
| 离线作业的输出长度差异导致 decode 批次收缩或抢占 | 按 job 聚合，用 EWMA 估计输出长度，比较长任务优先、短任务填补和 KV 预留 | 报作业级完成时间、吞吐、抢占和最长等待。该队列无饥饿保护，按目标负载的公平性要求选择 | Batch-Job-Aware Scheduler 面向离线批处理，根据空闲 KV 切换长短 job 优先。 [官方指南](https://docs.vllm.ai/projects/ascend/en/latest/user_guide/feature_guide/batch_job_aware_scheduler.html) |

## 多模态、服务入口和初始化

| 证据或代码切入点 | 实验 | 适用条件与验收 | 历史案例 |
| --- | --- | --- | --- |
| 媒体预处理或 encoder 成为主要 TTFT，纯文本同档负载较快 | 分别 profile CPU decode/resize/归一化、H2D、encoder。评估设备归一化、原生卷积、encoder graph/cache 或 E/P/D 分离 | 固定媒体尺寸/帧数/内容，覆盖 padding、变长帧、文本-only、数值精度、encoder 占用和 cache 命中 | Qwen3-VL-8B patch embedding 使用 Ascend 优化的 `BatchMatMulV2` 路径，算子 6.87→2.50 ms，500 请求 TTFT −0.95%、吞吐 +0.59%。Kimi-K3/K3.1 在 NPU 做等价像素归一化。 [#7017](https://github.com/vllm-project/vllm-ascend/pull/7017) [#21601](https://github.com/vllm-project/vllm-ascend/pull/21601) [EPD 指南](https://docs.vllm.ai/projects/ascend/en/latest/user_guide/feature_guide/epd_disaggregation.html) |
| API 线程/代理核饱和，吞吐对输入 token 列表长度敏感，设备仍空闲 | 去掉重复序列化/复制、复用连接、调整 tokenizer/代理 worker。检查日志、负载发生器、CPU 绑核与 NUMA | 隔离代理模测和真实模型测试，比较同输入输出与缓存命中，观察 event loop、CPU 迁移、p99。按 ARM/A2/A3 和进程实际分布验证绑核 | layerwise proxy 移除重复拷贝并启用 4 个 worker，mock 64K/C128 9.37→95.86 req/s。真实 A3 DeepSeek-V4-Flash 64K/C32 输出吞吐 428.45→439.68 tok/s。 [#24456](https://github.com/vllm-project/vllm-ascend/pull/24456) [CPU binding #6686](https://github.com/vllm-project/vllm-ascend/pull/6686) |
| 单步/总吞吐无明显回归但高负载抖动，Host 或 NPU allocator/通信异常 | 对照 NUMA、CPU affinity、allocator 碎片、内存水位、HCCL AIV/RDMA 模式与链路计数，逐项检查与图 capture 的兼容性 | 固定节点、CPU 配额和网络拓扑，观察 p99、内存峰值、吞吐和资源公平，核对 torch_npu/CANN/框架版本的约束 | 官方调优指南给出 malloc、NPU allocator、HCCL、NUMA 案例，并注明 `TASK_QUEUE_ENABLE=2` 与所列 ACLGraph capture 组合不兼容。 [系统调优指南](https://docs.vllm.ai/projects/ascend/en/latest/developer_guide/performance_and_debug/optimization_and_tuning.html) |
| 到 ready 前大段时间花在读权重、重排、JIT 重新编译或捕获大图 | 分拆 safetensors I/O、模型转换、通信初始化和 JIT。评估按 rank 的 post-process 快照、mmap+批量 H2D、权重分发与变体复用 | 比较冷/热重启、磁盘和 HBM、版本/模型/并行指纹、权重 alias、失败恢复及真实权重推理 | BigTensorLoader 快照在 910B 多个 dense、量化、多模态、MoE+MLA 模型中载入阶段快 2–7.7 倍，PR 报告生成输出逐字节一致。 [#16734](https://github.com/vllm-project/vllm-ascend/pull/16734) |

## 用指标区分相似瓶颈

| 需要区分的瓶颈 | 最小对照 |
| --- | --- |
| NPU 计算、内存受限或向量核控制开销 | 固定形状改变字节量，或固定字节量改变 programs/tiles。配合 Cube/Vector/scalar/MTE 计数。时间对照与计数一致时再下结论。 [#18613](https://github.com/vllm-project/vllm-ascend/pull/18613) |
| 通信模板低效、链路差或 rank 等待 | 用真实 payload 和进程组独立测集体通信，再和带计算依赖的串联、业务 trace 比较。检查 rank 到达时间、bytes/s、最大 rank 和拓扑映射。 [#22085](https://github.com/vllm-project/vllm-ascend/pull/22085) |
| 多流性能变化来自重叠还是单算子变化 | 保持算子、形状与线程数一致，仅切换重叠策略。记录并行区间、各核耗时、等待时间和实际减少的关键路径。 [#9504](https://github.com/vllm-project/vllm-ascend/pull/9504) |
| KV 池实际没有生效或 调用走了回退路径 | 把每次的 local/external hit 和有效命中 token 与 TTFT 对齐，加入本地清理、冷写、复用回读和离散前缀控制。 [#24503](https://github.com/vllm-project/vllm-ascend/pull/24503) |
| 图 replay 实际命中还是 eager 回退 | 用启动日志和 trace 同时查 capture 与 replay，再在桶边缘跑混合批、变长输入和真实权重。 [Graph Mode](https://docs.vllm.ai/projects/ascend/en/latest/user_guide/feature_guide/graph_mode.html) |
| 采集开销或排队噪声放大结果 | 单独无 profiler 计量 E2E，另取短窗口 trace。报告 request rate/concurrency、重复轮次和分位数。 [性能测试方法](https://docs.vllm.ai/projects/ascend/en/latest/developer_guide/performance_and_debug/performance_benchmark.html) |

## 选出下一轮实验

1. 从阶段指标选择一个临界环节，把候选写成「如果改掉这段路径，哪些事件、字节数或 rank 等待应减少」。缺 trace 时用代码位置和上界估算标成待证实，优先设计能推翻该假设的采集。
2. 给候选估算关键路径的理想上限。若某段占关键路径比例 `f`，加速 `s` 倍时，固定工作量且其他阶段不变的理想加速约为 `1 / (1 - f + f / s)`。重叠时间、排队、批大小和策略变化会破坏这个估算的前提。
3. 按预期 SLO/吞吐收益、证据强度、移植成本和回退风险排序。一个实验改变一个因素，至少保留同预算的业务负载 A/B。性能结果记录配置、形状、基线、采样方法、数值与回退条件。
4. 组合之前先验证功能对，包括 `FULL graph × spec`、`PCP/DCP × P/D`、`量化 × cache/精度`、`EPLB × graph padding`、`短请求优先 × 长请求公平性`。每轮重跑相同的端到端基准，再用新 trace 识别迁移后的瓶颈。

单条候选记录至少保留以下字段。将观察与假设分别写明，遇到合入后回退、恢复或改默认值时补上各自版本。

- 负载与目标 `阶段 / 芯片与版本 / 拓扑 / 形状 / 指标与 SLO`
- 观察与归因 `文件、事件或代码位置 / 命中路径 / 对照或缺失证据`
- 候选与代价 `机制 / 适用门槛 / 优化上界 / 启动、显存、正确性影响`
- 证据与验收 `历史 PR / 本地 A/B / 失败判据 / 回退配置`
