# SPDX-License-Identifier: Apache-2.0
"""Run with python -P tools/bench_device_top_p.py --out r5.json [--logits capture.pt]."""

import argparse
import importlib
import json
import runpy
import statistics
import time
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import torch
import torch_npu

from vllm_ascend.worker.v2.sample.device_top_p import REPAIR_CAP, device_top_p, prepare_device_top_p

r4 = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name("bench_deepselect_topk_topp.py"))))


def native(x, p):
    return torch_npu.npu_top_k_top_p(x, p=p, k=None)


def r4_or_native(x, p):
    output = r4.try_deepselect_topk_topp(x, None, p)
    return native(x, p) if output is None else output


def oracle_bridge(x, p, ready, bad_count, cap=REPAIR_CAP):
    # A correctness oracle only: always runs a full native filter.
    return torch.where(bad_count > cap, native(x, p), ready)


def fixture(name):
    x = torch.full((256, 129280), -12.0)
    x[:, :1024] = -torch.arange(1024) / 128
    p = torch.full((256,), 0.95)
    expected = None
    if name.startswith("bad"):
        expected = int(name[3:])
        # Disperse invalid rows among the valid rows, including both ends of the batch.
        order = torch.arange(256) * 139 % 256
        x[order[:expected]] = 0
    elif name == "offsets":
        x[0::2] += 100000.0
        x[1::2] -= 100000.0
        expected = 0
    elif name == "special":
        x[0, -1] = torch.nan
        x[1, 0] = torch.inf
        x[2].fill_(-torch.inf)
        x[3, :2048] = 5.0
        p[4] = x[4].double().softmax(0)[:399].sum().float()
        p[5] = 1e-7
        p[6] = 1.0 - 1e-7
        x[7, :2] = torch.tensor([-0.0, +0.0])
        x[8, -1] = -torch.inf
    else:
        raise ValueError(name)
    return x, p, expected


def measure(fns, warmup, repeats):
    traces = {name: {"wall_ms": [], "submit_ms": []} for name in fns}
    names = list(fns)
    for rep in range(warmup + repeats):
        # Rotate which implementation runs first in each paired repetition.
        offset = rep % len(names)
        for name in names[offset:] + names[:offset]:
            torch.npu.synchronize()
            start = time.perf_counter_ns()
            result = fns[name]()
            submitted = time.perf_counter_ns()
            torch.npu.synchronize()
            end = time.perf_counter_ns()
            del result
            if rep >= warmup:
                traces[name]["wall_ms"].append((end - start) / 1e6)
                traces[name]["submit_ms"].append((submitted - start) / 1e6)
    for t in traces.values():
        t["p50_wall_ms"] = statistics.median(t["wall_ms"])
        t["p50_submit_ms"] = statistics.median(t["submit_ms"])
    return traces


def bit_diff(ref, val):
    diff = ref.view(torch.int32) != val.view(torch.int32)
    return {"unequal_rows": int(diff.any(1).sum().item()), "unequal_bits_views": int(diff.sum().item())}


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--device", default="npu:0")
    ap.add_argument("--logits", type=Path, nargs="*")
    ap.add_argument("--logits-key", default="logits")
    ap.add_argument("--cases", nargs="*", default=["bad0", "bad11", "bad32", "bad33", "bad256", "offsets", "special"])
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--repeats", type=int, default=8)
    ap.add_argument("--bridge", default="modelri_top_p_bridge", help="Module exporting warmup and select_fallback")
    ap.add_argument(
        "--oracle-only",
        action="store_true",
        help="Run correctness without ModelRI. Disable end-to-end performance claims.",
    )
    args = ap.parse_args()
    if args.repeats < 1 or args.warmup < 0:
        ap.error("Expected repeats >= 1 and warmup >= 0")
    torch.npu.set_device(args.device)
    if args.oracle_only:
        bridge = oracle_bridge
    else:
        module = importlib.import_module(args.bridge)
        module.warmup(torch.device(args.device), cap=REPAIR_CAP)
        bridge = module.select_fallback
    sources = [*(args.logits or []), *args.cases]
    if not sources:
        ap.error("Supply captured logits or a synthetic case")
    report = {
        "bridge": "oracle_full_native_plus_where" if args.oracle_only else args.bridge,
        "device": torch.npu.get_device_name(args.device),
        "cases": [],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for src in sources:
        if isinstance(src, Path):
            cpu = r4.load_logits(src, args.logits_key)
            if cpu.shape != (256, 129280):
                raise ValueError(f"Expected a real M256 post-temperature capture: {src} has {cpu.shape}")
            p = torch.full((256,), 0.95)
            expected = None
        else:
            cpu, p, expected = fixture(src)
        x, p = cpu.to(args.device), p.to(args.device)
        del cpu
        ref = native(x, p)
        values, ids = r4._get_selector().topk(
            x, 1024, sorted=True, indices_type=torch.int32, abort_when_nan_found=False
        )
        ref_valid, _ = r4._p_only_eligibility(x, values, ids, p)
        row = {"source": str(src), "expected_bad": expected, "modes": {}}
        failed = False
        for mode in ("direct", "compact"):
            direct = mode == "direct"
            ready, count, valid, repair = prepare_device_top_p(x, p, direct=direct, diagnostics=True)
            val = bridge(x, p, ready, count, cap=REPAIR_CAP)
            bad = int(count.item())
            mismatch = bit_diff(ref, val)
            repaired = repair.tolist()
            rejected = (~valid).cpu().nonzero().flatten().tolist()
            evidence = dict(
                bad=bad,
                mismatched_certificate_rows=int((valid != ref_valid).sum().item()),
                repair_rows=repaired,
                invalid_covered=len(set(repaired) & set(rejected)),
                **mismatch,
            )
            row["modes"][mode] = evidence
            failed |= (
                mismatch["unequal_bits_views"] != 0
                or evidence["mismatched_certificate_rows"] != 0
                or len(set(repaired)) != REPAIR_CAP
                or evidence["invalid_covered"] != min(bad, REPAIR_CAP)
                or len(rejected) != bad
                or (expected is not None and expected != bad)
            )
            del val
        del ref, values, ids, ref_valid
        paired = {"native": partial(native, x, p), "r4": partial(r4_or_native, x, p)}
        for mode in ("direct", "compact"):
            direct = mode == "direct"
            paired["ready_" + mode] = partial(prepare_device_top_p, x, p, direct=direct)
            if not args.oracle_only:
                paired["total_" + mode] = partial(device_top_p, x, p, bridge, direct=direct)
        if not args.oracle_only:
            paired["bridge_only"] = partial(bridge, x, p, ready, count, cap=REPAIR_CAP)
        row["timing"] = measure(paired, args.warmup, args.repeats)
        for name in ("r4", "total_direct", "total_compact"):
            if name in row["timing"]:
                row["timing"][name]["p50_paired_saving_ms"] = statistics.median(
                    a - b for a, b in zip(row["timing"]["native"]["wall_ms"], row["timing"][name]["wall_ms"])
                )
        report["cases"].append(row)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
        print(
            src,
            "bad",
            bad,
            {k: round(v["p50_wall_ms"], 3) for k, v in row["timing"].items()},
            "passed",
            not failed,
            flush=True,
        )
        if failed:
            raise SystemExit(f"Failed bitwise equality, row selection or guard check: {src}")


if __name__ == "__main__":
    main()
