"""R207 A5, eager only. Build libmodelri_top_p_bridge.so before importing."""
import os
from pathlib import Path

import torch
import torch_npu  # registers PrivateUse1

_library = Path(os.environ.get("DSV41_MODELRI_LIBRARY", Path(__file__).with_name("libmodelri_top_p_bridge.so")))
torch.ops.load_library(str(_library))


def _anchor(device):
    device = torch.device("npu", device) if isinstance(device, int) else torch.device(device)
    if device.type != "npu":
        raise ValueError("ModelRI requires an NPU")
    return torch.empty(0, dtype=torch.uint8, device=device)


def warmup(device, cap=32):
    """Build and self-test on the CURRENT stream of device. Returns persistent bytes."""
    anchor = _anchor(device)
    with torch.npu.device(anchor.device):
        if torch.npu.is_current_stream_capturing():
            raise RuntimeError("ModelRI bridge startup requires eager execution")
        return torch.ops.dsv41_modelri.warmup(anchor, cap)


def select_fallback(logits, p, ready_result, bad_count, cap=32):
    """Return a fresh dense output on the caller stream. Requires previous warmup.

    ready_result must already be exact for the entire batch when 0 <= bad_count
    <= 32, including original-CANN results for all marked rows in that bucket.
    If the count is negative or >32, return native full-width CANN(logits,p).
    """
    with torch.npu.device(logits.device):
        if torch.compiler.is_compiling():
            raise RuntimeError("ModelRI bridge v1 supports eager calls only")
        # D2D copies address row-major values directly. Metadata-only checks
        # exclude NZ/padded storage even if PyTorch view strides are contiguous.
        if any(torch_npu.get_npu_format(t) not in (0, 2) for t in (logits, p, ready_result, bad_count)):
            raise ValueError("ModelRI bridge requires ordinary dense ND storage")
        return torch.ops.dsv41_modelri.select_fallback(logits,p,ready_result,bad_count,cap)


def close(device):
    """Drain and release the current device/stream's state during shutdown."""
    return torch.ops.dsv41_modelri.close(_anchor(device))
