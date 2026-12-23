# Remap Index K slots

`remap_index_slots(source, output, shards, rank)` writes owner-local token slots
into the caller's persistent output and returns it. Inputs are disjoint,
equal-length contiguous 1-D INT32/INT64 tensors on one NPU;
`shards > 0` and `0 <= rank < shards`. Source is read-only.

For nonnegative slot `s`, page `p = s // 128` belongs to rank `p % shards`.
The owner writes `(p // shards) * 128 + s % 128`; negative and nonowner slots
write `-1`. Larger scheduling spans contain consecutive local pages.

`AscendMiniMaxM3IndexerMetadataBuilder` validates page/TP geometry, reads the
Index K group's native slot mapping and slices its separate persistent INT64
output to the same length. Raw slots derive from allocated scheduling blocks
before sharding. This call chain guarantees the contract without duplicate
runtime checks. Empty inputs launch nothing; output addresses remain stable.

The physical page size 128 matches the MSA Index K cache/scoring layout.
A conservative power-of-two tile of 256 bounds each program's live slot,
page and owner vectors; it is independent of page geometry, not a tuned optimum.
Only shard count, page size and tile are constexpr; rank and slot count are
runtime arguments. Warmup and graph capture use the same public wrapper.

`test_indexer_dcp_group_slots_on_graph_replay` in
`tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_msa_m3_index_postprocess.py`
checks TP2/TP4, shared/split tables, cross-page writes, padding and replay
addresses against an independent PyTorch oracle.

## Sharded decode preparation

### Description

For a uniform decode batch, `AscendMiniMaxM3IndexerMetadataBuilder.build`
calls `prepare_index_decode` once to fill the slot and length buffers before
local scoring. This MiniMax M3 path uses the same owner mapping as
`remap_index_slots`. It uses the group's physical slot IDs directly, so the
physical pages can be out of order.

For a sequence of length `L` including `Q` queries, the context is `L - Q`.
When the model forces recent pages, the scoring range ends before the last
page. Otherwise it includes the partial tail. Count the tokens from this
range on pages owned by the current rank to get the local scoring length.

Query `j` (zero-based) sees `max(0, ceil((L - Q + j + 1) / 128))` pages.
Subtract the forced recent pages, clamp to zero and count pages owned by
this rank. This gives the per-query candidate limit. The kernel clears all
remaining entries of the limit buffer, even when a batch shrinks.

### Parameters

| Parameter | Role | Shape and type |
| --- | --- | --- |
| `source`, `output` | Read global slots and write owner-local slots | Matching 1-D slot buffers as above |
| `seq_lens` | Read lengths including queries | INT32 `[B]` |
| `context`, `local` | Write context and local scored lengths | INT32 `[B]` each |
| `limits` | Write page limits and clear the unused tail | INT32 `[capacity]`, capacity at least `B * Q` |
| `shards`, `rank` | Page striping and local owner | Integers with `shards > 1` and `0 <= rank < shards` |
| `query_len`, `local_blocks` | Uniform width Q and forced recent pages | Positive and nonnegative integers respectively |

### Constraints

All tensors are contiguous and disjoint on one NPU. The builder owns the
persistent outputs. It retains the separate operations for empty, mixed or
unsupported batches. The full-graph path uses the same buffer addresses on
each step. This shared implementation has been exercised on A3.

### Origin and differences

This combines the builder's PyTorch length arithmetic, local length conversion
and slot remapping in one launch. The grid covers the largest buffer. Each
output has its own write mask. Rank, slot count, request count, capacity, Q
and forced page count stay dynamic. Shard count, page size, vector tile,
pointer types and alignment can affect specialization. There is no separate
warmup entry.

### Test cases

The CPU reference checks exact integers across page boundaries, speculative
queries, invalid slots, long histories and shorter batches reusing the buffer.

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_remap_index_slots.py
```
