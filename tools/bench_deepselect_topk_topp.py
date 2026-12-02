"""Replay the historical R4 host-synchronized filter, including its guards and fallbacks.

From the repo root: python -P tools/bench_deepselect_topk_topp.py --out result.json --logits capture.pt
"""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
import torch_npu

from vllm_ascend.worker.v2.sample.deepselect_topk_topp import (
    _CDF_MARGIN,
    _P_ONLY_CAP,
    _VOCAB,
    _compact_filter,
    _get_selector,
)

_CANDIDATES = 2048
_MAX_REQUEST_K = 1024


def _eligible_rows(values, indices, k, p, vocab):
    # DeepSelect emits descending FP32 values. Clamp gather indices even for
    # unsupported requests before testing the whole batch's eligibility.
    kth_index = k.long().clamp(1, _MAX_REQUEST_K).unsqueeze(1) - 1
    kth = values.gather(1, kth_index)
    valid = (k > 0) & (k <= _MAX_REQUEST_K) & (p > 0) & (p <= 1)
    valid &= (kth[:, 0] > values[:, -1]) & torch.isfinite(values).all(dim=1)
    # With abort_when_nan_found=False an input NaN produces invalid token IDs.
    valid &= (indices.amin(dim=1) >= 0) & (indices.amax(dim=1) < vocab)

    # Guard FP32 nucleus boundary decisions on both the exact-k and the
    # tie-inclusive interpretation of the kth threshold. All shifted exp
    # terms are <= 1. No full-vocabulary value is needed for this guard.
    weights = (values - values[:, :1]).exp()
    cumulative = weights.cumsum(dim=1)
    exact_mass = cumulative.gather(1, kth_index)
    kept = values >= kth
    inclusive_mass = torch.where(kept, weights, 0.0).sum(dim=1, keepdim=True)
    for mass in (exact_mass, inclusive_mass):
        near = (cumulative - p[:, None] * mass).abs() <= _CDF_MARGIN * mass
        valid &= (p == 1) | ~((near & kept).any(dim=1))
    return valid


def _p_only_eligibility(logits, values, ids, p):
    # The candidate-normalized CDF equals the full-vocabulary CDF divided
    # by the candidates' mass. Compute the full denominator before truncation.
    # Never add the shift back. Near a large common offset FP32 can round
    # distinct full-vocab and candidate logsumexp values to the same float.
    maxima = values[:, :1]
    if logits.device.type == "npu":
        from vllm_ascend.ops.triton.sample.centered_exp_sum import centered_exp_sum

        full_sum = centered_exp_sum(logits, maxima)
    else:
        full_sum = (logits - maxima).exp().sum(dim=1, keepdim=True)
    cumulative = (values - maxima).exp().cumsum(dim=1)
    cdf = cumulative / full_sum
    mass = cdf[:, -1]
    cut = (cdf < p[:, None]).sum(dim=1, keepdim=True).clamp(max=_P_ONLY_CAP - 1)
    previous = (cut - 1).clamp(min=0)
    following = (cut + 1).clamp(max=_P_ONLY_CAP - 1)
    score = values.gather(1, cut)
    prior_cdf = torch.where(cut > 0, cdf.gather(1, previous), 0.0)
    valid = (
        (mass > p + _CDF_MARGIN)
        & (p > 0)
        & (p < 1)
        & torch.isfinite(mass)
        & torch.isfinite(values).all(dim=1)
        & (ids.amin(dim=1) >= 0)
        & (ids.amax(dim=1) < logits.shape[1])
    )
    # Reject cuts that might split a tie, cross a FP32 rounding boundary, or
    # require seeing a value just outside the selected candidates.
    clear = (
        ((cut == 0) | (score != values.gather(1, previous)))
        & (cut < _P_ONLY_CAP - 1)
        & (score != values.gather(1, following))
        & (p[:, None] - prior_cdf > _CDF_MARGIN)
        & (cdf.gather(1, cut) - p[:, None] > _CDF_MARGIN)
    )
    return valid & clear[:, 0], p / mass


def _p_only(logits, values, ids, p):
    valid, adjusted_p = _p_only_eligibility(logits, values, ids, p)
    flags = valid.tolist()  # Eager host synchronization is part of the measured cost.
    fast = [i for i, use in enumerate(flags) if use]
    if len(fast) * 2 <= len(flags):
        return None
    if len(fast) == len(flags):
        indices, _, filtered = _compact_filter(values, ids, None, adjusted_p)
        return torch.full_like(logits, -torch.inf).scatter_(1, indices, filtered)
    good = torch.tensor(fast, device=logits.device, dtype=torch.long)
    bad = torch.tensor([i for i, use in enumerate(flags) if not use], device=logits.device, dtype=torch.long)
    indices, _, filtered = _compact_filter(values[good], ids[good], None, adjusted_p[good])
    out = torch.full_like(logits, -torch.inf)
    out[good[:, None], indices] = filtered
    out.index_copy_(0, bad, torch_npu.npu_top_k_top_p(logits[bad], k=None, p=p[bad]))
    return out


def try_deepselect_topk_topp(logits, k, p):
    """Return dense filtered logits or None to invoke the original CANN path."""
    if (
        logits.device.type != "npu"
        or logits.dtype != torch.float32
        or logits.ndim != 2
        or logits.shape[0] == 0
        or logits.shape[1] != _VOCAB
        or not logits.is_contiguous()
        or p is None
        or p.dtype != torch.float32
        or p.device != logits.device
        or p.shape != (logits.shape[0],)
        or not p.is_contiguous()
        or (
            k is not None
            and (k.dtype != torch.int32 or k.device != logits.device or k.shape != p.shape or not k.is_contiguous())
        )
        or torch.compiler.is_compiling()
        or torch.npu.is_current_stream_capturing()
    ):
        return None
    deep_select = _get_selector()
    if deep_select is None:
        return None
    alignment = deep_select.get_stride_requirement()[0]
    if logits.data_ptr() % alignment or logits.stride(0) * logits.element_size() % alignment:
        return None
    values, ids = deep_select.topk(
        logits,
        _P_ONLY_CAP if k is None else _CANDIDATES,
        sorted=True,
        indices_type=torch.int32,
        abort_when_nan_found=False,
    )
    if k is None:
        return _p_only(logits, values, ids, p)
    if not _eligible_rows(values, ids, k, p, logits.shape[1]).all().item():
        return None
    # Stable vocabulary order within the candidate set is essential when
    # BF16-upcast logits have ties. k and p are the real row parameters.
    ids, values, filtered = _compact_filter(values, ids, k, p)
    # Different native sorting widths can order equal keys differently. If
    # nucleus filtering splits a tied score group, keep the original tie order.
    kept = torch.isfinite(filtered)
    cutoff = torch.where(kept, values, torch.inf).amin(dim=1, keepdim=True)
    if ((values == cutoff) & ~kept).any().item():
        return None
    return torch.full_like(logits, -torch.inf).scatter_(1, ids, filtered)


def load_logits(path, key):
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        data = load_file(str(path))
    elif path.suffix == ".npy":
        import numpy as np

        data = torch.from_numpy(np.load(path, allow_pickle=False))
    else:
        data = torch.load(path, map_location="cpu", weights_only=True)
    x = data[key] if isinstance(data, dict) else data
    if x.ndim != 2 or x.dtype != torch.float32 or x.shape[1] != 129280:
        raise ValueError("Expected post-temperature FP32 logits [rows, 129280]")
    return x.contiguous()


def synthetic(rows, kind):
    gen = torch.Generator().manual_seed(1202)
    x = torch.randn(rows, 129280, generator=gen).bfloat16().float()
    if kind == "bf16_upcast":
        return x.mul_(4)
    if kind == "peaked":
        x.mul_(0.1).sub_(16)
        x[:, :256] = torch.linspace(6, 2, 256)
    elif kind == "ties":
        x.fill_(-20)
        x[:, :2049] = 5
    return x


def full_filter(x, k, p):
    return torch_npu.npu_top_k_top_p(x, k=k, p=p)


def guarded_filter(x, k, p):
    y = try_deepselect_topk_topp(x, k, p)
    return full_filter(x, k, p) if y is None else y


def main():
    import deep_select

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--logits", type=Path, nargs="+", help="Post-temperature .pt/.npy/.safetensors tensors")
    parser.add_argument("--logits-key", default="logits")
    parser.add_argument("--top-k", type=int, default=0, help="Actual sampling top-k. Zero runs true p-only.")
    parser.add_argument("--p", type=float, default=0.95)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--rows", type=int, default=256, help="Synthetic rows per case")
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=2)
    args = parser.parse_args()
    if not (0 < args.p <= 1 and args.top_k >= 0 and args.rows >= 1 and args.repeats >= 1 and args.warmup >= 0):
        parser.error("Invalid shape, sampling parameters or iteration counts")
    torch.npu.set_device(args.device)
    result = dict(
        request_top_k=args.top_k,
        p=args.p,
        device=torch.npu.get_device_name(args.device),
        input_stage="post-temperature",
        mode="eager host wall time including synchronization",
        cases=[],
    )
    sources = args.logits or ["bf16_upcast", "peaked", "ties"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for src in sources:
            cpu = load_logits(src, args.logits_key) if isinstance(src, Path) else synthetic(args.rows, src)
            x = cpu.to(args.device)
            del cpu
            k = torch.full((len(x),), args.top_k, device=x.device, dtype=torch.int32) if args.top_k else None
            p = x.new_full((len(x),), args.p)

            ref = full_filter(x, k, p)
            val = try_deepselect_topk_topp(x, k, p)
            used = val is not None
            if val is None:
                val = full_filter(x, k, p)
            equal = (ref == val) | (ref.isnan() & val.isnan())
            diff = (~equal).sum(1).tolist()
            support = (torch.isfinite(val) != torch.isfinite(ref)).sum(1).tolist()
            examples = []
            for row, n in enumerate(diff):
                if n and len(examples) < 6:
                    ids = (~equal[row]).nonzero().flatten()[:8].tolist()
                    examples.append(
                        dict(row=row, token_ids=ids, reference=ref[row, ids].tolist(), candidate=val[row, ids].tolist())
                    )
            del ref, val, equal
            times = {"full": [], "candidate_including_fallback": []}
            coverage = None
            if k is None:
                values, ids = deep_select.topk(
                    x, 1024, sorted=True, indices_type=torch.int32, abort_when_nan_found=False
                )
                valid, adjusted = _p_only_eligibility(x, values, ids, p)
                coverage = int(valid.sum().item())
                del values, ids, valid, adjusted
            for rep in range(args.warmup + args.repeats):
                ordered = [("full", full_filter), ("candidate_including_fallback", guarded_filter)]
                for name, fn in ordered if rep % 2 == 0 else reversed(ordered):
                    torch.npu.synchronize()
                    start = time.perf_counter_ns()
                    output = fn(x, k, p)
                    torch.npu.synchronize()
                    ms = (time.perf_counter_ns() - start) / 1e6
                    del output
                    if rep >= args.warmup:
                        times[name].append(ms)
            medians = {key: statistics.median(v) for key, v in times.items()}
            case = dict(
                source=str(src),
                shape=list(x.shape),
                actual_compact_execution=used,
                p_only_eligible_rows=coverage,
                effective_fast_rows=(coverage if k is None else len(x)) if used else 0,
                unequal_rows=sum(n > 0 for n in diff),
                unequal_values=sum(diff),
                support_diff=sum(support),
                mismatch_examples=examples,
                wall_ms=times,
                p50_ms=medians,
                paired_saving_p50_ms=statistics.median(a - b for a, b in zip(*times.values())),
            )
            result["cases"].append(case)
            args.out.write_text(json.dumps(result, indent=2) + "\n")
            print(
                src, "fast rows", case["effective_fast_rows"], "unequal rows", case["unequal_rows"], medians, flush=True
            )
    if any(c["unequal_values"] for c in result["cases"]):
        raise SystemExit("Candidate output differs from full CANN; see JSON.")


if __name__ == "__main__":
    main()
