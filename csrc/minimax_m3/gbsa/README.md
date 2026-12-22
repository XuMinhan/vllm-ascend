# MiniMax M3 C8 GenericBlockSparseAttention on Ascend A3

This standalone Ascend C kernel consumes ordered Top16 page IDs from the indexer.
It keeps the original two or three requests in the GBSA batch, even when the
[MSA scorer](../msa_index_score/) splits the queries into 128 groups.
The model's default dispatch and installed CANN headers stay unchanged.

## Implementation

[attention.asc](attention.asc) supplies the fixed tiling and launches a mixed
kernel on 20 Cube cores and 40 Vector cores. [gbsa.patch](gbsa.patch) changes
five headers in a private copy of the CANN operator.

- Resolve four page addresses together for each 512-token tile.
- Use separate buffer slots for four rounds. Schedule up to three rounds ahead
  and keep the last PV completion separate from the first three.
- Handle the causal tail with vector masks and preserve the reduction order.
- Compute the three online softmax correction factors together after the fourth
  probability tile. Keep the original FP32 multiply and add order.
- Signal the final sum early so normalization can overlap with PV updates.

The launcher and patch share the workspace layout. Keep the three 2 MiB
tiling fields together with the patched offsets and allocate 16 MiB of scratch.

## Build and verify

Use AArch64 A3 with Bisheng, patch and the installed CANN Ascend C sources.
The reference headers came from CANN 9.3.0.P253. Check other SDK versions
before building. The header check runs without an NPU.

```bash
cd csrc/minimax_m3/gbsa
source /usr/local/Ascend/cann/set_env.sh
src="$ASCEND_HOME_PATH/opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/ascendc/generic_block_sparse_attention/op_kernel"
bash build.sh "$src" --check
out=$(mktemp -d)
bash build.sh "$src" "$out"
python3 verify.py --cpu
python3 verify.py "$out/gbsa.so" --steps 0 4 --repeat 4
python3 verify.py "$out/gbsa.so" --repeat 4
```

[verify.py](verify.py) needs PyTorch. Device checks also require torch_npu
and cann_ops_transformer with C8 MSA, GBSA and GBSA metadata support.
Run the verifier as a separate process. It disables the torch_npu host queue
for direct launches on the current NPU stream.

The 13 layouts use 117760 shared prefix tokens and 13312 suffix tokens per
request. Both paths receive identical random quantized inputs, native MSA
page IDs, scales and schedule metadata. The verifier checks BF16 output bits
before and after timing. Each time is the median of five groups of NPU events
using the same input buffers. The reported delta is native minus specialized
time in ms. Input generation, page selection, schedule construction and
output checks are outside the timed region.

## Calling contract

Use the launcher only for full prefill batches with 16384 queries, 16 Q heads,
one KV head, 128 channels, 128 tokens per page and at most 131072 KV tokens
per request. Use causal masking, quantization mode 7, softmax precision 0,
scale 1/sqrt(128), no split reduction and no LSE output. Use the installed
operator for other shapes, layouts, mixed batches and decode.

Pass the current stream, an array of 15 device addresses, the original batch
size B, table width 1040 and the schedule's consistent TopK flag to
`m31_launch`. The final three arguments are uint32. Keep buffers 32-byte
aligned and alive until the stream finishes. P denotes physical page capacity.

| Slot | Tensor | Type | Shape |
| --- | --- | --- | --- |
| 0 | Q | INT8 | [16384, 16, 128] |
| 1, 2 | K, V | INT8 | [P, 128, 1, 128] each |
| 3 | Ordered logical page IDs | INT32 | [1, 16384, 16] |
| 4 | Counts, all 16 | INT32 | [1, 16384] |
| 5 | Native GBSA metadata | INT32 | [1024] |
| 6 | Cumulative query offsets | INT64 | [B + 1] |
| 7 | KV lengths | INT32 | [B] |
| 8 | Block table | INT32 | [B, 1040] |
| 9 | Attention output | BF16 | [16384, 16, 128] |
| 10 | Scratch | UINT8 | 16 MiB |
| 11 | Q scale | FP32 | [16384, 16] |
| 12 | K scale | FP32 | [P, 1, 128] |
| 13 | V scale | FP32 | [1, 128] |
| 14 | P quantization scale | FP32 | [1] |

Use TND queries and a shared PA_BBND cache. Each 33280-byte physical page
holds 16384 bytes of K, then 16384 bytes of V and 128 FP32 K scales.
The leading strides in elements are 33280, 33280 and 8320 respectively.
