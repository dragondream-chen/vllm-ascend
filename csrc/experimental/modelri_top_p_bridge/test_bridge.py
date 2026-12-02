"""Single-A5 offline routing and lifetime test. Checks masks and retained FP32 bits."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch
import torch_npu
from modelri_top_p_bridge import close, select_fallback, warmup


def run(device, cross_stream):
    torch.npu.set_device(device)
    torch.manual_seed(1202)
    streams=[torch.npu.current_stream(device)]
    if cross_stream:
        streams.append(torch.npu.Stream(device=device))
    retained=[]
    for stream in streams:
        with torch.npu.stream(stream):
            print("warmup_bytes", warmup(device), flush=True)
    try:
        # Several calls are enqueued before the first comparison. Keep earlier
        # outputs live so aliasing internal scratch would be detected.
        for seq,n in enumerate((0,33,11,256,32,-1,0,33)):
            stream=streams[seq % len(streams)]
            with torch.npu.stream(stream):
                x=torch.randn((256,129280),dtype=torch.float32,device=device)
                p=torch.full((256,),.95,dtype=torch.float32,device=device)
                full=torch_npu.npu_top_k_top_p(x,k=None,p=p)
                # Sentinel deliberately differs from full. This tests branch
                # selection independently of a sampler guard implementation.
                ready=full.clone()
                ready[:,0]=1000.+seq
                row=torch.arange(256,device=device,dtype=torch.int32)
                count=(row<n).sum(dtype=torch.int32) if n>=0 else row[0]-1
                out=select_fallback(x,p,ready,count)
                assert out.data_ptr()!=ready.data_ptr()
                expected=ready if 0<=n<=32 else full
                # Reduce on device to keep peak memory low while retaining a
                # few full outputs across scratch reuse (first and last).
                mismatch=(out.view(torch.int32)!=expected.view(torch.int32)).sum()
                retained.append((stream,n,mismatch,out if seq in (0,7) else None,
                                 expected if seq in (0,7) else None))
        for stream,n,mismatch,out,expected in retained:
            with torch.npu.stream(stream):
                failures=int(mismatch.item())
                if out is not None:
                    failures+=int((out.view(torch.int32)!=expected.view(torch.int32)).sum().item())
            print("bad_count",n,"mismatch",failures,flush=True)
            if failures: raise AssertionError("ModelRI output mismatch")
        if cross_stream:
            producer,consumer=streams
            with torch.npu.stream(producer):
                x=torch.randn((256,129280),dtype=torch.float32,device=device)
                p=torch.full((256,),.95,device=device)
                ready=torch.full_like(x,1202.)
                bad=torch.zeros((),dtype=torch.int32,device=device)
                produced=producer.record_event()
            with torch.npu.stream(consumer):
                consumer.wait_event(produced)
                out=select_fallback(x,p,ready,bad)
            del x,p,ready,bad
            with torch.npu.stream(producer):
                for _ in range(3):
                    torch.zeros((256,129280),dtype=torch.float32,device=device)
            with torch.npu.stream(consumer):
                if not bool((out==1202.).all().item()):
                    raise AssertionError("producer allocator reused an input before ModelRI consumption")
    finally:
        for stream in streams:
            with torch.npu.stream(stream):
                close(device)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="npu:0")
    ap.add_argument("--cross-stream", action="store_true")
    args=ap.parse_args()
    run(args.device,args.cross_stream)
