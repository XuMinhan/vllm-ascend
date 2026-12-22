# MiniMax M3 C8 MsaIndexScore on Ascend A3

This standalone Ascend C implementation targets prefill with CANN tiling key 33.
It exposes the full operator and separate score and TopK phases for testing.
It leaves the model's default dispatch and the installed CANN files unchanged.

## Implementation

- [msa_driver.asc](msa_driver.asc) launches the mixed kernel on 20 Cube cores and 40 Vector cores.
- [wide.patch](wide.patch) and [page16.inc](page16.inc) implement page selection.
  Eight adjacent rows share a transfer. Sort32 and truncated merges select 16 pages per row,
  then order the page IDs by ascending index. A tie across ranks 16 and 17 uses the original selection rule.
  The vector path handles 921–1024 visible pages. Shorter rows use the existing selector.
- [rprefetch.patch](rprefetch.patch) pairs Fixpipe writes, batches the FP32 epilogue for complete
  64-row by 64-page history windows, shifts the key scale buffer by 256 bytes and groups reverse
  acknowledgments by four tiles. The current score transfer starts before the next scale prefetch.
  Partial and masked windows retain the native reduction logic.

## Build and verify

The reference headers came from the CANN 9.3.0.P253 installation on AArch64 A3.
The installed SDK must include the Ascend C sources, Bisheng and its dependencies.
Changes to the SDK headers may require refreshing the patches.
The header check uses a private temporary copy and requires no NPU.

```bash
cd csrc/minimax_m3/msa_index_score
source /usr/local/Ascend/cann/set_env.sh
src="$ASCEND_HOME_PATH/opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/ascendc/msa_index_score/op_kernel"
bash build.sh "$src" --check
out=$(mktemp -d)
bash build.sh "$src" "$out"
```

[verify.py](verify.py) requires PyTorch. Device checks also require torch_npu and
cann_ops_transformer with msa_index_score_v2.

```bash
python3 verify.py --cpu
python3 verify.py "$out" --steps 0 4 --repeat 4
python3 verify.py "$out" --repeat 4
python3 verify.py "$out" --boundaries
```

The three timing labels have different baselines.

| Label | Score | TopK |
| --- | --- | --- |
| cann | Installed CANN | Installed CANN |
| stock.so | Original score | Vector page selection |
| cursor.so | Optimized score | Vector page selection |

The verifier checks visible FP32 score bits, ordered IDs and counts against the installed op.
It uses random quantized inputs and zero queries for ties. Only the random inputs are timed.
Each of 13 layouts uses a 920-page shared prefix and 104-page suffixes.
Each layout reuses input buffers across six alternating rounds and reports the median in ms.
The separate phase measurements include their own launch overhead.
Boundary tests cover 17 through 1024 visible pages.

## Call contract

`launch_msa` takes the current stream, the following device pointers in order, then
`uint32_t phase` and `uint32_t chunks`. Use contiguous 32-byte aligned buffers and two chunks.
Phase 0 runs score and TopK together, phase 1 only computes scores, and phase 2 selects
pages from previously written scores. Maintain stream ordering and buffer lifetime.

| Argument | Type | Shape or meaning |
| --- | --- | --- |
| q | INT8 | [16384, 1, 128] |
| key | INT8 | [P, 128, 1, 128] in BBND layout |
| qs | FP32 | [16384, 1] |
| ks | FP32 | [P, 1, 128] |
| table | INT32 | [128, 1040] with valid physical page IDs in [0, P) and zeros after the current page |
| cu | INT32 | [129] with cu[i] = 128 × i |
| lengths | INT32 | [128] with lengths[i] = 128 × (first[i] + 1) |
| first | INT32 | [128] with zero-based current logical page IDs from 16 to 1023 |
| scores | FP32 | [16384, 1040] workspace, only visible scores are defined |
| ids | INT32 | [16384, 16] ordered logical page IDs |
| scratch | UINT8 | 64 MiB, last 64 KiB hold 16384 INT32 counts |

The caller must split prefill into 128 page-aligned groups of 128 queries.
Use the standard operator for other shapes, cache types, decode and mixed batches.
