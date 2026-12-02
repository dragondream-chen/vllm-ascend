"""Exercise the existing R207 bridge with bounded NPU memory and CPU bit checks."""
import argparse
import torch
import torch_npu


M, V = 256, 129280
COUNTS = (0, 33, 11, 256, 32, -1, 0, 33)


def report(stage, device):
    print(stage, "allocated", torch.npu.memory_allocated(device),
          "reserved", torch.npu.memory_reserved(device), flush=True)
    get_info = getattr(torch.npu, "mem_get_info", None)
    if get_info is not None:
        print("driver_free_total", get_info(device), flush=True)


def compare(out, native_cpu, sentinel=None):
    failures = 0
    for start in range(0, M, 8):
        obs = out.narrow(0, start, 8).cpu().view(torch.int32)
        expected = native_cpu.narrow(0, start, 8)
        if sentinel is not None:
            expected = expected.clone()
            expected[:, 0].fill_(sentinel)
        failures += int(torch.count_nonzero(obs != expected.view(torch.int32)))
    return failures


def run(args):
    from modelri_top_p_bridge import close, select_fallback, warmup

    device = torch.device(args.device)
    torch.npu.set_device(device)
    torch.set_num_threads(2)
    producer = torch.npu.current_stream(device)
    consumer = torch.npu.Stream(device=device) if args.cross_stream else producer
    report("before_oracle", device)
    # Load the native CANN kernels independently before any ModelRI state exists.
    gen = torch.Generator().manual_seed(1202)
    cpu_x = torch.randn((M, V), generator=gen, dtype=torch.float32)
    x = cpu_x.to(device)
    p = torch.full((M,), 0.95, device=device)
    oracle = torch_npu.npu_top_k_top_p(x, k=None, p=p)
    native_cpu = oracle.cpu()
    del oracle
    torch.npu.empty_cache()
    report("native_oracle_complete", device)
    if args.native_only:
        out = torch_npu.npu_top_k_top_p(x, k=None, p=p)
        mismatches = compare(out, native_cpu)
        print("native_repeat_mismatch", mismatches, flush=True)
        assert mismatches == 0
        return
    with torch.npu.stream(consumer):
        print("warmup_bytes", warmup(device), flush=True)
        report("one_stream_warmed", device)
    try:
        # Exactly two independent outputs coexist. There is no device-wide
        # boolean sum or CPU readback between submissions in the pair.
        for pair in range(0, len(COUNTS), 2):
            jobs = []
            for seq in (pair, pair + 1):
                n = COUNTS[seq]
                sentinel = 1202.0 + seq
                with torch.npu.stream(producer):
                    # Distinct storage per call. Without allocator stream recording
                    # the producer could reclaim the tensors after the consumer enqueues.
                    logits = x.clone()
                    probs = p.clone()
                    ready = torch.empty_like(x)
                    ready.copy_(native_cpu)
                    ready[:, 0].fill_(sentinel)
                    bad = torch.empty((), device=device, dtype=torch.int32)
                    bad.fill_(n)
                    if args.cross_stream:
                        produced = producer.record_event()
                with torch.npu.stream(consumer):
                    if args.cross_stream:
                        consumer.wait_event(produced)
                    out = select_fallback(logits, probs, ready, bad)
                    assert out.data_ptr() != ready.data_ptr()
                del logits, probs, ready, bad
                jobs.append((n, sentinel, out))
            if args.cross_stream:
                with torch.npu.stream(producer):
                    pressure = torch.empty_like(x).fill_(-321.)
                    del pressure
            with torch.npu.stream(consumer):
                for n, sentinel, out in jobs:
                    mismatch = compare(out, native_cpu, sentinel if 0 <= n <= 32 else None)
                    print("bad_count", n, "bit_mismatches", mismatch, flush=True)
                    if mismatch:
                        raise AssertionError("incorrect branch or tensor contents")
            del jobs, out
        report("all_eight_matched", device)
    finally:
        with torch.npu.stream(consumer):
            close(device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--cross-stream", action="store_true")
    parser.add_argument("--native-only", action="store_true")
    run(parser.parse_args())
