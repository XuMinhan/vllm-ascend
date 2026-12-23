# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu  # noqa: F401

from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.dcp_test_utils import local_visible_lengths
from vllm_ascend.ops.triton.msa.remap_index_slots import prepare_index_decode, remap_index_slots


@pytest.mark.parametrize("shards,rank", [(tp, rank) for tp in (2, 4) for rank in range(tp)])
@pytest.mark.parametrize(
    "num_slots,source_dtype,output_dtype,base",
    [
        (0, torch.int64, torch.int64, 0),
        (1, torch.int32, torch.int32, 0),
        (48, torch.int64, torch.int64, 0),  # Six requests with DSpark 7.
        (255, torch.int32, torch.int64, (1 << 31) - 3 * 4 * 128),
        (256, torch.int64, torch.int32, 1 << 30),
        (257, torch.int64, torch.int64, 1 << 40),
        (2051, torch.int64, torch.int64, 0),  # Chunked Prefill with a tail.
    ],
)
def test_remap_index_slots_and_replay(shards, rank, num_slots, source_dtype, output_dtype, base):
    page_size = 128
    global_slots = torch.arange(3 * shards * page_size, device="cpu").view(3, shards, page_size) + base
    # Enumerate this rank's tokens instead of repeating the kernel's page formula.
    owned_slots = global_slots[:, rank].flatten()
    values = (torch.arange(num_slots, device="cpu") * 131) % global_slots.numel() + base
    boundaries = torch.tensor([0, -1, -129, 127, 128, 129, 255, 256, 511, 512, global_slots.numel() - 1], device="cpu")
    boundaries = torch.where(boundaries >= 0, boundaries + base, boundaries)
    count = min(num_slots, boundaries.numel())
    values[:count] = boundaries[:count]
    values = values.to(source_dtype)
    source = values.npu()
    storage = torch.full((num_slots + 2,), -123, dtype=output_dtype, device="npu")
    output = storage[1:-1]
    addresses = source.data_ptr(), output.data_ptr()
    graph = torch.npu.NPUGraph()
    for step, current_values in enumerate((values, torch.full_like(values, -1), values.roll(1))):
        source.copy_(current_values)
        output.fill_(-123)
        if step == 0:
            assert remap_index_slots(source, output, shards, rank) is output
        elif num_slots:
            if step == 1:
                with torch.npu.graph(graph):
                    remap_index_slots(source, output, shards, rank)
            graph.replay()
        expected = torch.searchsorted(owned_slots, current_values.to(torch.int64)) + base // shards
        expected = torch.where(torch.isin(current_values.to(torch.int64), owned_slots), expected, -1).to(output_dtype)
        torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
        torch.testing.assert_close(source.cpu(), current_values, rtol=0, atol=0)
        assert (source.data_ptr(), output.data_ptr()) == addresses
        assert storage[0].item() == storage[-1].item() == -123


@pytest.mark.parametrize("shards,rank", [(s, r) for s in (2, 4, 8) for r in range(s)])
@pytest.mark.parametrize(
    "batch,query_len,local_blocks,capacity",
    [(1, 1, 0, 1), (15, 8, 1, 256), (36, 8, 4, 1024), (32, 8, 0, 256), (85, 3, 2, 257)],
)
def test_prepare_index_decode(shards, rank, batch, query_len, local_blocks, capacity):
    page = 128
    lengths = torch.tensor([129, 0, 127, 128, 513, 1028, 4096, 131072], dtype=torch.int32)
    lengths = lengths.repeat((batch + 7) // 8)[:batch]
    slots = torch.arange(batch * query_len, dtype=torch.int64) * 131
    slots[::7] = -1
    slots[-1] = (1 << 33) + page * rank + 127
    source = slots.npu()
    output = torch.empty_like(source)
    context = torch.empty(batch, dtype=torch.int32, device="npu")
    local = torch.empty_like(context)
    storage = torch.full((capacity + 2,), -7, dtype=torch.int32, device="npu")

    # Reuse the same allocation for a shorter batch. No old page limits may survive.
    for n in (batch, 1):
        seq = lengths[:n].npu()
        prepare_index_decode(
            source, output, seq, context[:n], local[:n], storage[1:-1], shards, rank, query_len, local_blocks
        )
        scored = lengths[:n]
        if local_blocks:
            scored = (scored - 1).clamp_min(0) // page * page
        visible = lengths[:n, None] - torch.arange(query_len - 1, -1, -1, dtype=torch.int32)
        pages = ((visible + page - 1) // page - local_blocks).clamp_min(0)
        expected = torch.zeros(capacity, dtype=torch.int32)
        expected[: n * query_len] = local_visible_lengths(pages.flatten(), shards, rank, 1)
        assert torch.equal(storage[1:-1].cpu(), expected)
        assert storage[0].item() == storage[-1].item() == -7
        assert torch.equal(context[:n].cpu(), lengths[:n] - query_len)
        assert torch.equal(local[:n].cpu(), local_visible_lengths(scored, shards, rank, page))
        assert torch.equal(seq.cpu(), lengths[:n])

    owned = (slots >= 0) & (slots // page % shards == rank)
    expected_slots = torch.where(owned, slots // (shards * page) * page + slots % page, -1)
    assert torch.equal(output.cpu(), expected_slots)
    assert torch.equal(source.cpu(), slots)
