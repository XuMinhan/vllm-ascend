# SPDX-License-Identifier: Apache-2.0
"""Compare the A3 C8 GBSA kernel with CANN on one A3 using identical sparse pages."""

import argparse
import ctypes as ct
import json
import os
import statistics
from pathlib import Path

# ctypes bypasses the torch_npu host queue. Set this before importing torch.
if __name__ == "__main__":
    os.environ["TASK_QUEUE_ENABLE"] = "0"

import torch  # noqa: E402

PAGE, TOPK, PREFIX, SUFFIX, ROWS = 128, 16, 117760, 13312, 16384


def layout(step):
    pos, left = step * ROWS % SUFFIX, ROWS
    batch = []
    while left:
        length = min(SUFFIX - pos, left)
        batch.append((PREFIX + pos, length))
        left -= length
        pos = 0
    batch.sort(key=lambda item: item[1])
    begin, lens = torch.IntTensor(batch).T
    cu = torch.tensor([0, *lens.tolist()], dtype=torch.int32).cumsum(0, dtype=torch.int32)
    ends = begin + lens
    table = torch.zeros((len(batch), 1040), dtype=torch.int32)
    shared = PREFIX // PAGE
    table[:, :shared] = torch.arange(shared)
    pages = shared
    for i, end in enumerate(ends.tolist()):
        count = end // PAGE - shared
        table[i, shared : shared + count] = torch.arange(pages, pages + count)
        pages += count
    return cu, ends, table, pages


def signature(meta, batch):
    header = meta.flatten()[:16].cpu().tolist()
    if header[:2] != [0x5341534D, 8] or header[3:6] != [20, ROWS, 0] or header[8] != 2:
        raise RuntimeError(f"Unexpected GBSA metadata {header}")
    for flag in (0, 1):
        value = 2166136261
        for i in (batch, 16, 1, PAGE, 1, PAGE, TOPK, ROWS, 1, 0, flag):
            for b in i.to_bytes(4, "little"):
                value = ((value ^ b) * 16777619) & 0xFFFFFFFF
        if header[11] & 0xFFFFFFFF == value:
            return flag
    raise RuntimeError(f"Unexpected GBSA signature {header}")


def timer(fn, repeats):
    fn()
    fn()
    torch.npu.synchronize()
    timings = []
    for _ in range(5):
        start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
        start.record()
        for _ in range(repeats):
            fn()
        end.record()
        end.synchronize()
        timings.append(start.elapsed_time(end) / repeats)
    return round(statistics.median(timings), 5)


def rand8(*shape):
    import torch_npu

    x = torch.randn(*shape, PAGE, device="npu", dtype=torch.bfloat16)
    y, s = torch_npu.npu_dynamic_quant(x.view(-1, PAGE))
    return y.view_as(x), torch.where(s > 0, s, 1.0).view(*shape)


def run(launch, step, repeat):
    from cann_ops_transformer.ops import generic_block_sparse_attention as gbsa
    from cann_ops_transformer.ops import generic_block_sparse_attention_metadata as schedule
    from cann_ops_transformer.ops import msa_index_score_v2

    cu, seq, table, pages = layout(step)
    mask = torch.triu(torch.ones(2048, 2048, dtype=torch.int8), 1).npu()
    iq, iqs = rand8(ROWS, 1)
    ik, iks = rand8(pages, PAGE, 1)
    q, qs = rand8(ROWS, 16)
    k, ks = rand8(pages, PAGE, 1)
    v = torch.randn(pages, PAGE, 1, PAGE, device="npu", dtype=torch.bfloat16)
    vs = v.float().abs().amax((0, 1)).clamp_min(1e-6) / 127
    vi = (v.float() / vs).round().clamp(-127, 127).to(torch.int8)
    ps = torch.full((1,), 127.0, device="npu")
    del v
    cache = torch.empty((pages, 33280), dtype=torch.int8, device="npu")
    k = cache[:, :16384].view_as(k).copy_(k)
    vi = cache[:, 16384:32768].view_as(vi).copy_(vi)
    ks = cache[:, 32768:].view(torch.float32).view(pages, 1, PAGE).copy_(ks.transpose(1, 2))
    assert (k.stride(0), vi.stride(0), ks.stride(0)) == (33280, 33280, 8320)
    # Use the installed MSA on the original requests. Only GBSA is under test.
    first = ((seq - cu.diff()) // PAGE).npu()
    packed, limits, pt = cu.npu(), seq.npu(), table.npu()
    result = msa_index_score_v2(
        iq,
        ik,
        first,
        return_choice=1,
        topk=TOPK,
        block_table=pt,
        query_scale=iqs,
        key_scale=iks.transpose(1, 2),
        atten_mask=mask,
        actual_seq_qlen=packed,
        actual_seq_klen=limits,
        layout_key="BBND",
        sparse_mode=3,
        init_blocks=0,
        local_blocks=1,
    )
    idx = (result[0] if isinstance(result, tuple) else result).contiguous()
    assert idx.shape == (1, ROWS, TOPK) and idx.dtype == torch.int32
    assert int(idx.min()) >= 0 and int(idx.max()) < int(seq.max()) // PAGE
    assert (idx[:, :, 1:] > idx[:, :, :-1]).all()
    maxlen = int(cu.diff().max())
    batch, width = table.shape
    cu, seq, table = packed.long(), limits, pt
    count = torch.full((1, ROWS), TOPK, dtype=torch.int32, device="npu")
    opts = dict(
        cu_seqlens_q=cu,
        seqused_kv=seq,
        layout_q="TND",
        layout_kv="PA_BBND",
        mask_mode=1,
        quant_mode=7,
        softmax_precision=0,
    )
    meta = schedule(idx, count, 16, 1, PAGE, [1, PAGE], max_seqlen_q=maxlen, **opts)
    flag = signature(meta, batch)

    def native():
        return gbsa(
            q,
            k,
            vi,
            idx,
            count,
            [1, PAGE],
            metadata=meta,
            block_table=table,
            softmax_scale=PAGE**-0.5,
            return_softmax_lse=False,
            attention_out_dtype=torch.bfloat16,
            q_dequant_scale=qs,
            k_dequant_scale=ks,
            v_dequant_scale=vs,
            p_quant_scale=ps,
            **opts,
        )[0]

    ref = native()
    out = torch.full_like(ref, float("nan"))
    scratch = torch.empty(16 << 20, dtype=torch.uint8, device="npu")
    tensors = (q, k, vi, idx, count, meta, cu, seq, table, out, scratch, qs, ks, vs, ps)
    assert cu.dtype == torch.int64 and seq.dtype == idx.dtype == table.dtype == torch.int32
    assert ref.isfinite().all() and ref.dtype == torch.bfloat16 and ref.numel() == q.numel()
    assert all(t.device == q.device and t.data_ptr() % 32 == 0 for t in tensors)
    assert all(t.is_contiguous() for i, t in enumerate(tensors) if i not in (1, 2, 12))
    ptrs = (ct.c_void_p * len(tensors))(*(t.data_ptr() for t in tensors))
    stream = ct.c_void_p(torch.npu.current_stream().npu_stream)

    def probe():
        launch(stream, ptrs, batch, width, flag)

    def compare():
        torch.npu.synchronize()
        # Bitwise, including signed zero. Copies are outside the timed window.
        a, b = ref.cpu().view(torch.int16), out.cpu().view(torch.int16)
        if not torch.equal(a, b):
            raise AssertionError(f"step {step} has {int((a != b).sum())} BF16 bit mismatches")

    torch.npu.synchronize()
    probe()
    compare()
    t0, t1 = timer(native, repeat), timer(probe, repeat)
    compare()
    print(
        json.dumps(
            dict(step=step, batch=batch, exact=True, native_ms=t0, specialized_ms=t1, delta_ms=round(t0 - t1, 5))
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("library", type=Path, nargs="?", default=Path("gbsa.so"))
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--steps", type=int, nargs="+", choices=range(13), default=list(range(13)))
    parser.add_argument("--repeat", type=int, default=4)
    parser.add_argument("--cpu", action="store_true", help="Check all batch layouts without an NPU.")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.cpu:
        for step in range(13):
            cu, lengths, table, pages = layout(step)
            assert len(lengths) in (2, 3) and table.shape == (len(lengths), 1040)
            assert cu[0] == 0 and cu[-1] == ROWS and (cu.diff() > 0).all()
            assert ((cu % PAGE) == 0).all() and ((lengths % PAGE) == 0).all()
            assert (lengths - cu.diff() >= PREFIX).all() and lengths.max() == PREFIX + SUFFIX
            visible = torch.arange(table.size(1))[None, :] < lengths[:, None] // PAGE
            assert (table[~visible] == 0).all() and torch.equal(table[visible].unique(), torch.arange(pages))
        print("PASS CPU metadata for all 13 layouts")
        raise SystemExit()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    import torch_npu  # noqa: F401

    torch.npu.set_device(args.device)
    torch.manual_seed(17)
    lib = ct.CDLL(str(args.library.resolve()), mode=ct.RTLD_LOCAL)
    lib.m31_launch.argtypes = [ct.c_void_p, ct.POINTER(ct.c_void_p), ct.c_uint32, ct.c_uint32, ct.c_uint32]
    lib.m31_launch.restype = None
    for phase in args.steps:
        run(lib.m31_launch, phase, args.repeat)
