# SPDX-License-Identifier: Apache-2.0
"""A3 key 33. Compare native CANN, the wide baseline and the R24 optimized kernel."""

import argparse
import ctypes
import json
import os
import statistics
from pathlib import Path

# ctypes launches directly on the hardware stream, outside torch-npu's host queue.
os.environ["TASK_QUEUE_ENABLE"] = "0"
import torch  # noqa: E402

N, B, W, H = 16384, 128, 1040, 920


def layout(step, boundaries=False):
    if boundaries:
        pages = (torch.arange(128, dtype=torch.int32) + 127 * step) % 1008 + 17
        pages[-1] = 1024
        pages = pages[torch.randperm(128)]
        table = torch.zeros((128, W), dtype=torch.int32)
        table[:, :1024] = torch.stack([torch.randperm(2048, dtype=torch.int32)[:1024] for _ in range(128)])
        table[torch.arange(W)[None, :] >= pages[:, None]] = 0
        return table, torch.arange(129, dtype=torch.int32) * B, pages * B, pages - 1, 2048
    seq = torch.arange(128, dtype=torch.int32) + step * 128 % 104
    owner, pos = seq // 104, H + seq % 104
    width = 1024 + int(owner[-1]) * 104
    table = torch.zeros((128, W), dtype=torch.int32)
    logical = torch.arange(1024, dtype=torch.int32).expand(128, -1).clone()
    logical[:, H:] += owner[:, None] * 104
    table[:, :1024] = torch.randperm(width, dtype=torch.int32)[logical.long()]
    table[torch.arange(W)[None, :] > pos[:, None]] = 0
    # vLLM 0.34 orders scheduled owners by ascending query length.
    ends = torch.where(pos[:-1] == 1023)[0].tolist() + [127]
    pieces = [torch.arange(a + 1, b + 1) for a, b in zip([-1, *ends[:-1]], ends, strict=True)]
    order = torch.cat(sorted(pieces, key=len))
    return table[order], torch.arange(129, dtype=torch.int32) * B, (pos[order] + 1) * B, pos[order], width


def library(path):
    fn = ctypes.CDLL(str(path.resolve()), mode=ctypes.RTLD_LOCAL).launch_msa
    fn.argtypes = [ctypes.c_void_p] * 12 + [ctypes.c_uint32] * 2
    fn.restype = None
    return fn


def compare(a, b, name):
    a, b = a.cpu(), b.cpu()
    if a.dtype == torch.float32:
        a, b = a.view(torch.int32), b.view(torch.int32)
    mismatch = a != b
    count = int(mismatch.sum())
    print(name, "diff", count, flush=True)
    if count:
        i = tuple(mismatch.nonzero()[0].tolist())
        raise ValueError(f"{name} first mismatch {i}, got {a[i]} expected {b[i]}")


def bench(fns, repeat):
    for fn in fns.values():
        fn()
        fn()
    torch.npu.synchronize()
    times = {k: [] for k in fns}
    keys = list(fns)
    for _ in range(6):
        for k in keys:
            a, b = [torch.npu.Event(enable_timing=True) for _ in range(2)]
            a.record()
            for _ in range(repeat):
                fns[k]()
            b.record()
            b.synchronize()
            times[k].append(a.elapsed_time(b) / repeat)
        keys.reverse()
    return {k: round(statistics.median(v), 5) for k, v in times.items()}


def run(args, libs, step):
    """Check both libraries against CANN on one layout, then time the same buffers.

    Score-only writes the FP32 workspace consumed by TopK-only. The two
    implementations must agree on every visible score before sharing it.
    """
    table, cu, end, pos, npages = layout(step, args.boundaries)
    tensors = [x.npu() for x in (table, cu, end, pos)]
    bt, cuq, seq, first = tensors
    mask = torch.triu(torch.ones(2048, 2048, dtype=torch.int8), 1).npu()

    def rand8(*shape):
        x = torch.randn(*shape, 128, device="npu", dtype=torch.bfloat16)
        y, s = torch_npu.npu_dynamic_quant(x.view(-1, 128))
        return y.view_as(x), torch.where(s > 0, s, 1.0).view(*shape)

    q, qs = rand8(N, 1)
    k, ks = rand8(npages, B, 1)
    ks = ks.transpose(1, 2)

    def native(raw=False):
        out = msa_index_score_v2(
            q,
            k,
            first,
            block_table=bt,
            query_scale=qs,
            key_scale=ks,
            atten_mask=mask,
            actual_seq_qlen=cuq,
            actual_seq_klen=seq,
            layout_key="BBND",
            sparse_mode=3,
            init_blocks=0,
            local_blocks=1,
            **({} if raw else dict(return_choice=1, topk=16)),
        )
        return out[0] if isinstance(out, tuple) else out

    score = torch.full((N, W), -1.0e30, device="npu", dtype=torch.float32)
    ids = torch.full((N, 16), -1, device="npu", dtype=torch.int32)
    scratch = torch.empty(64 * 1024**2, device="npu", dtype=torch.uint8)
    inputs = [q, k, qs, ks, bt, cuq, seq, first, score, ids, scratch]
    sizes = [
        (N, 1, 128),
        (npages, 128, 1, 128),
        (N, 1),
        (npages, 1, 128),
        (128, W),
        (129,),
        (128,),
        (128,),
        (N, W),
        (N, 16),
        (64 * 1024**2,),
    ]
    dtypes = [torch.int8] * 2 + [torch.float32] * 2 + [torch.int32] * 4 + [torch.float32, torch.int32, torch.uint8]
    assert int(table.min()) >= 0 and int(table.max()) < npages
    assert int(cu[-1]) == N and (cu.diff() == 128).all() and (end == (pos + 1) * 128).all()
    assert int(pos.min()) >= (16 if args.boundaries else 920) and int(pos.max()) < 1024
    assert ks.stride(0) == 128 and ks.stride(2) == 1 and qs.stride(0) == 1
    for x, shape, dtype in zip(inputs, sizes, dtypes, strict=True):
        assert x.device == q.device and x.device.type == "npu" and tuple(x.shape) == shape and x.dtype == dtype
        assert x.is_contiguous() and x.data_ptr() % 32 == 0
        if hasattr(torch_npu, "get_npu_format"):
            assert torch_npu.get_npu_format(x) in (0, 2), (x.shape, torch_npu.get_npu_format(x))
    count_bytes = scratch[-4 * N :]
    assert len(inputs) == 11
    ptrs = [int(torch.npu.current_stream().npu_stream), *(x.data_ptr() for x in inputs)]

    def call(name, phase):
        libs[name](*ptrs, phase, args.chunks)

    cur = pos.repeat_interleave(B)
    visible = torch.arange(1024)[None, :] <= cur[:, None]
    phases = [0, 1, 2]
    for case in ("random", "ties"):
        if case == "ties":
            q.zero_()
            qs.fill_(1.0)
        ref = native()[0].cpu()
        raw = native(True)[0].contiguous().cpu()
        print("case", case, "step", step, "reference", tuple(raw.shape), tuple(ref.shape), flush=True)
        assert raw.shape[0] == N and raw.shape[1] >= 1024 and raw.dtype == torch.float32
        assert ref.shape == (N, 16) and (ref.diff(dim=-1) > 0).all() and torch.equal(ref[:, -1], cur)
        valid_raw = raw[:, :1024][visible]
        for name in libs:
            ids.fill_(-1)
            score.fill_(-1.0e30)
            count_bytes.zero_()
            torch.npu.synchronize()
            print("launch", name, "phase", phases[0], flush=True)
            call(name, phases[0])
            torch.npu.synchronize()
            compare(score.cpu()[:, :1024][visible], valid_raw, f"{name} visible FP32")
            compare(ids, ref, f"{name} ordered IDs")
            compare(count_bytes.cpu().view(torch.int32), torch.full_like(cur, 16), f"{name} counts")
        if case == "ties" or args.boundaries:
            continue
        for phase in phases:
            ops = {name: (lambda name=name, phase=phase: call(name, phase)) for name in libs}
            if phase == 0:
                ops["cann"] = native
            ms = bench(ops, args.repeat)
            print(
                json.dumps(
                    dict(
                        step=step,
                        chunks=args.chunks,
                        phase=["full", "score", "topk"][phase],
                        ms=ms,
                        saved_ms=round(ms["stock"] - ms["cursor"], 5),
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path, nargs="?", default=Path("."))
    p.add_argument("--device", type=int, default=0)
    p.set_defaults(chunks=2)
    p.add_argument("--steps", type=int, nargs="+")
    p.add_argument("--repeat", type=int, default=5)
    p.add_argument("--boundaries", action="store_true")
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    args.steps = args.steps or range(8 if args.boundaries else 13)
    torch.manual_seed(173)
    if args.cpu:
        for boundaries in [True, False]:
            all_pages = set()
            for step in range(8 if boundaries else 13):
                t, c, n, h, capacity = layout(step, boundaries)
                assert t.min() >= 0 and t.max() < capacity and (t[torch.arange(W)[None, :] > h[:, None]] == 0).all()
                assert ((h + 1) * B == n).all() and (c.diff() == B).all() and int(c[-1]) == N
                all_pages.update((h + 1).tolist())
            assert all_pages == set(range(17 if boundaries else 921, 1025))
        print("PASS CPU metadata for 13 warm steps and all allowed lengths 17..1024")
        raise SystemExit()
    import torch_npu
    from cann_ops_transformer.ops import msa_index_score_v2

    torch.npu.set_device(args.device)
    libs = {name: library(args.directory / (name + ".so")) for name in ["stock", "cursor"]}
    for step in args.steps:
        run(args, libs, step)
