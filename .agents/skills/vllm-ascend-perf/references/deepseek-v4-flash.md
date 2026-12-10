# DeepSeek‑V4‑Flash 从 Day 0 到稳态优化

范围为公开发布分支、主线和相关文档，主线审阅截至 2026‑12‑10 的 `0100800244595a0f0ed41e4c92f61de337532512`。以下为所选模型的主要优化路径与依赖，并穿插 V4 家族相关的反例。日期按公开 Git 记录。除另行说明，数值来自 PR 作者公开实验。 [主线审阅基点](https://github.com/vllm-project/vllm-ascend/commit/0100800244595a0f0ed41e4c92f61de337532512)

## 04‑24 至 05‑20 · 发布当天先让整条链路可用

- **Day 0 发布分支。** 04‑24 DeepSeek 发布 Flash/Pro 预览，同日 Flash 接入 `releases/v0.13.0` 并打 `v0.13.0rc3`，SHA `bbe9bc0d9`。Day 0 支持含架构注册、DSA C1/C4/C128 和量化索引器、压缩比例感知 KV block、compressor/tiling、mHC、MoE/EP、W8A8、MTP、decode graph、Mooncake P/D 配方。单节点文档列 A2 8×64 GB / A3 16×64 GB、TP8+EP、`FULL_DECODE_ONLY`、MTP 一个 draft token，`max-model-len=65536`。PR 报告 Flash E2E 测试通过，长度和性能数值未披露。次日 RFC 把 Pro、W4A8、prefix cache 与 KV pool 等列入后续工作。 [官方发布](https://deepseek.com/en/news/v4-preview/) · [#8648](https://github.com/vllm-project/vllm-ascend/pull/8648) · [rc3](https://github.com/vllm-project/vllm-ascend/releases/tag/v0.13.0rc3) · [当日配方](https://github.com/vllm-project/vllm-ascend/blob/bbe9bc0d90f31afbc5c79175ae30daa2d23f3ebd/docs/source/tutorials/DeepSeek-V4.md#L127-L203) · [#8690](https://github.com/vllm-project/vllm-ascend/issues/8690)
- **落主线。** 05‑18 `b4f010098` 先移植 compressor、QLI、sparse shared KV、GMM/SwiGLU、HC 和 hash routing 等 op 及 torch/meta 绑定；05‑20 `7bce23cc0` 集成模型、DSA backend、cache 组与调度、Mooncake、W4A8/W4A16/W8A8 等权重映射及 `ascend_0day_model` 注册。新模型 Day 0 需一起验证权重、runtime 和 cache state 的端到端契约；各个图模式与 SoC 的兼容性随后逐项实测。 [#9228](https://github.com/vllm-project/vllm-ascend/pull/9228) · [#9270](https://github.com/vllm-project/vllm-ascend/pull/9270)

## 05‑21 至 06‑04 · 融合、重叠、长 prefill 和图模式

| 日期与分类 | 看到的限制 → 合入机制 | 证据与迁移条件 |
| --- | --- | --- |
| 05‑21 · 小算子融合 | 复合 `hc_pre` 改走 `npu_hc_pre_v2`，meta 只推导 shape。 | 该 PR 的 950 路径对 `batch > 512` 且不按 8192 对齐回退。复用时先测 shape、dtype、workspace、图捕获和回退。 [#9396](https://github.com/vllm-project/vllm-ascend/pull/9396) |
| 05‑22 至 05‑23 · Cube/Vector 重叠 | C4 compressor 的 `weights_proj` 与 indexer/KV scatter 并行，随后拆 quant(Vector)/matmul(Cube) 并交错索引流水。 | 查 event 和 wait 位置、同引擎争抢、混批/图 replay。按当时提交为 opt-in。另一 PR 修复 FlashComm1 后分片 hidden state 直接交给 MTP 导致 stale/NaN、接受率下降的问题，通过 gather 恢复完整输入。 [#9450](https://github.com/vllm-project/vllm-ascend/pull/9450) · [#9441](https://github.com/vllm-project/vllm-ascend/pull/9441) · [#9436](https://github.com/vllm-project/vllm-ascend/pull/9436) |
| 05‑25 · 稀疏索引复用 | F 层计算并写 TopK，S 层读取前一个 F 层的 indices，省掉 QLI。05 月 PR 文字描述为跨 decode steps，但合入 diff 有同一 forward 的 F/S 层与 prefill/decode buffer 切片，09 月 DSA‑CP 修复明确了逐层语义。 | 作者报告 Flash、910B4、32K/1K、频率 4 时 1,423→1,554 tok/s、TTFT 6182→5813 ms、TPOT 186.4→171.8 ms、GPQA‑Diamond −0.51 分，并发数和分位数未披露。09 月才给旧 DSA‑CP 路径补齐复用。复用的是索引，各层仍写自己的 KV。 [#9390](https://github.com/vllm-project/vllm-ascend/pull/9390) · [合入 diff](https://github.com/vllm-project/vllm-ascend/commit/711a09f73) · [#14914](https://github.com/vllm-project/vllm-ascend/pull/14914) |
| 05‑26 至 05‑29 · 计算通信与 CP | pure prefill 先在 SP 本地分片算 wq_a/wkv，再 all‑gather 更小的中间值并双流重叠；后续 DSA‑CP 增加分序列计算、本地 Q projection 与 gather 重叠。 | DSA‑CP PR 的 DP2TP8、`max-num-batched-tokens=16384`，64K 输入/1 输出、BS2，TTFT 11082→5861 ms，对照为 V1+FC1。适用于该序列/头分布与配置。PR 表格未披露此项的硬件型号和分位数。逐个测短长 prefill 与 mixed。 [#9504](https://github.com/vllm-project/vllm-ascend/pull/9504) · [#9531](https://github.com/vllm-project/vllm-ascend/pull/9531) |
| 06‑03 至 06‑04 · graph / SoC | PIECEWISE 将 `vllm::dsa_forward` 设为分图边界；另加 Ascend 950 支持。 | Day 0 配方已有 FULL_DECODE_ONLY。这一步覆盖不同模式与硬件。量化图、动态图 padding 和 draft 的稳定性均有单独分支。 [#9935](https://github.com/vllm-project/vllm-ascend/pull/9935) · [#9757](https://github.com/vllm-project/vllm-ascend/pull/9757) |

## 06‑17 至 08‑27 · 从 attention 到整步和整请求

- **P/D 数据路径与 prefix。** 06‑17 Mooncake connector 适配 V4；07‑01 修复 MTP 下 DSV4 前缀命中为 0 的场景；另一提交并行化接收。按实际 prefix token、压缩块/页和 cache group 查看命中，用相同请求测 first/follow-up，校验 P/D 各自的 layout、长度与 finalization。 [#10342](https://github.com/vllm-project/vllm-ascend/pull/10342) · [#11107](https://github.com/vllm-project/vllm-ascend/pull/11107) · [#10548](https://github.com/vllm-project/vllm-ascend/pull/10548)
- **把压缩元数据搬到 NPU。** 06‑30 `cbfe0e147` 把 compressed RoPE 与 slot mapping 从 host compact 路径移到独立 AscendC op，区分压缩位置和原 RoPE 位置，并为 padding 写入 `-1`/identity。合入时各层仍在消费前调用该 op。8 卡 A2 Flash W4A8 MTP、输入/输出 127/128、非 CP、每档 10 次，C1 TPOT `34.60±1.70 → 25.34±0.80 ms`，C10 `40.15±0.44 → 30.54±0.40 ms`。CP 仅报告候选，需单独配对。 [#10741](https://github.com/vllm-project/vllm-ascend/pull/10741) · [合入代码](https://github.com/vllm-project/vllm-ascend/blob/cbfe0e14716c92c963af3903bc323c86c08f40e7/vllm_ascend/attention/dsa_v1.py#L2271)
- **跨 cache group 消重。** 07‑24 将 DSA‑CP 每步各 group 重新计算的 clamp/cumsum/offset/mask 和本地 RoPE 等复用，并用 Triton 合并小 kernel。作者 trace 中 Flash、MTP=1 的 metadata build 阶段约 `23→10 ms/step`。移植时明确 cache 生命周期按 step，区分 group invariant 和物理 block/slot。 [#12193](https://github.com/vllm-project/vllm-ascend/pull/12193)
- **DSpark 接入与草稿小 kernel。** 07‑21 合入 DSpark，随后适配 DSA‑CP。08‑14 将输入展开 Triton kernel 从 `grid=[1]` 内循环改为每请求一个 program。作者在 16×910B2C、Flash‑0731‑W8A8、TP8/DP2/EP16、DSpark 7 草稿、32K 已缓存 + 32K 新输入、2K 输出的表格中记录 `433→638 tok/s`、TPOT `29.5→19.9 ms`、HumanEval `0.8476` 持平。摘要与附带命令的 `--parallel` 分别为 32 和 16，复跑前需确认。相同记录中多种 collective 的耗时也下降，提示缩短 rank 迟到可能改善通信观察值。 [#11431](https://github.com/vllm-project/vllm-ascend/pull/11431) · [#13249](https://github.com/vllm-project/vllm-ascend/pull/13249) · [#14066](https://github.com/vllm-project/vllm-ascend/pull/14066)
- **跨层复用压缩元数据。** 08‑25 #14932 提出复用方案，该 PR 后续关闭。08‑27 `7c76bc2fa` 合入 `releases/v0.26.0rc`，常规 DSA 和 DSA‑CP 在同次 forward 的同一 cache group、同一投机子步复用 op 输出。发布分支凭 metadata 类型隔离混批中的 prefill 与 decode。09‑05 主线移植 `803283f99` 使用重构后的统一 metadata，在 forward context 里按 cache group 缓存。两版均在合并的 MTP 或 DSpark 进入下一子步时清空缓存。 [#14932](https://github.com/vllm-project/vllm-ascend/pull/14932) · [发布分支 #14994](https://github.com/vllm-project/vllm-ascend/pull/14994) · [主线 #15844](https://github.com/vllm-project/vllm-ascend/pull/15844)

## 09‑02 至 10‑28 · 规模化后遇到的边界

- **元数据/图重放的长尾。** 09‑04 异步构建 metadata；09‑05 合并多 group slot mapping；09‑29 固定请求 tile 并用 launch grid 扩展，避免按请求数量级产生 JIT 变体。V4‑Pro 的 dirty block-table 优化合入后随后回退以隔离 nightly 回归，公开记录只构成调查动机，无法据此锁定根因。测试图命中、边界 batch、空 DP rank、启动和首个新 shape。 [#15443](https://github.com/vllm-project/vllm-ascend/pull/15443) · [#15289](https://github.com/vllm-project/vllm-ascend/pull/15289) · [#17346](https://github.com/vllm-project/vllm-ascend/pull/17346) · [#17470](https://github.com/vllm-project/vllm-ascend/pull/17470)
- **缓存容量与量化。** 10‑07 A2/A3、Runner V2 上给 512 元素 C4 state 用含量化元数据的 258 B packed INT4 slot；SWA/C128 等保留原 dtype。该提交限制 BF16 model、特定 head dims、无 CP/transfer 等，且依赖匹配 CANN operators；10‑09 再调 framework 路径。内存优化要同时看 KV blocks/preemption、实际吞吐、长上下文精度和多一层解码的代价。 [#17676](https://github.com/vllm-project/vllm-ascend/pull/17676) · [#18037](https://github.com/vllm-project/vllm-ascend/pull/18037)
- **草稿深度与真实供给。** 10‑28 的 32 卡 A2 P/D 记录先排除 TP1 上实际 disabled 的 FlashComm1。16K 场景下，受该配置的 `max_num_seqs*(1+draft) <= 256` 约束，draft=4/51 槽在约 89% 占用下取得表内最高相对吞吐；draft=1/128 的客户端只喂到约 28% 槽位，不能作为饱和对照。扫深度时同时调实际 batch、并发和容量。 [#20043](https://github.com/vllm-project/vllm-ascend/pull/20043)

## 11‑27 至 12‑07 · 容量和 serving 收尾

- **分层 KV offload。** 11‑27 在 V4 Flash/Pro Prefill 侧用少量 HBM buffer 跨层复用，并在 Store save 和相关 P→D send 完成后再回收。两台 950DT 的 Flash 数据中，8K P chunk、32 prefixes，等 KV 预算的 B32/C32 为 112,193→555,741 个全局 blocks，mean TTFT 45.08→49.03 s。128K 输入、输出 1、C32，DRAM 池配置；对照普通 layerwise pooling，候选为三组共享 buffer。该版本 decode KV 和 MTP draft KV 常驻，DSpark 组合未覆盖。 [#22024](https://github.com/vllm-project/vllm-ascend/pull/22024)
- **Mooncake 主机热路径。** 11‑27 矢量化 descriptor、复用组内 offsets、裁剪 SWA 保留窗；12‑07 的通用实现又把重复地址计算和 metaserver 线程等待改为数组批处理与 async I/O。后者报告单 CPU worker、128 请求的合成地址准备微基准 `168.83→142.57 ms`（仅比较最后的预分配改动），并附同一候选、不同 connector 模式下的 Qwen3.6‑35B‑A3B A3 数据。整个 PR 对上游 main 的 NPU A/B 待测。 [#22661](https://github.com/vllm-project/vllm-ascend/pull/22661) · [#24305](https://github.com/vllm-project/vllm-ascend/pull/24305)
- **压缩 KV 的保留块。** 12‑05 `a3036f6eb` 让 `compressor_metadata` 将命中保留空块 `block_id=0` 的行输出为无效 slot，避免图预热的 padding KV 写入保留页。移植时按目标模型的 block table 契约校验保留块、padding 和空 DP rank。 [#23637](https://github.com/vllm-project/vllm-ascend/pull/23637)
- **代理服务。** 12‑07 避免长 token ID payload 的 deep copy 并支持多 worker。在 PR 的 A3 Flash layerwise P/D、warm prefix、65538/256、C32 场景，输出 `428.45→439.68 tok/s`。mock 代理的约 10× QPS 用于识别可扩展性，真实收益见实际服务数据。 [#24456](https://github.com/vllm-project/vllm-ascend/pull/24456)

## 用在下一个模型

以真实权重和代表 shape 完成 Day 0 smoke/精度基线，同时确认 eager 和拟用的图模式。先沿请求路径检查跨 cache group 共用、按层/按步重复、padding、无效 KV 和实际生效的开关。对余下耗时，用单 op、单 step、端到端三层对照逐级验证。Flash 的几条大收益分别来自长 prefill 的上下文分片、短 decode 的 metadata 同步、并发 draft 的 AIV 并行和长历史 KV 的内存容量，各自对应不同负载。

短 decode 实验把 host metadata 和目标 kernel 的 CPU→NPU 提交联系起来，先在 CP=1 诊断 #10741 对应的路径，记录 draft、host gap 和 TPOT。长 prompt 实验在 4K/32K/64K 各桶记录 p95 TTFT、集体通信暴露、NPU 内存与 KV hit，再对比每种并行布局。以自己的模型、卡型、版本和业务请求复跑。 [Flash 部署与调优指南](https://github.com/vllm-project/vllm-ascend/blob/0100800244595a0f0ed41e4c92f61de337532512/docs/source/tutorials/models/DeepSeek-V4-Flash.md)
