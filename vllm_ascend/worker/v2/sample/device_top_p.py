# SPDX-License-Identifier: Apache-2.0
"""Fixed-capacity p-only A5 replay candidate. The caller supplies a warmed overflow bridge."""

import os
from functools import cache
from threading import Lock

import torch
import torch_npu
from vllm.logger import init_logger

from vllm_ascend.ops.triton.sample.centered_exp_sum import centered_exp_sum
from vllm_ascend.ops.triton.sample.device_top_p import write_candidates
from vllm_ascend.worker.v2.sample.deepselect_topk_topp import (
    _CDF_MARGIN,
    _P_ONLY_CAP,
    _VOCAB,
    _compact_filter,
    _get_selector,
)

REPAIR_CAP = 32
logger = init_logger(__name__)
_bridge_owners = {}
_bridge_owner_lock = Lock()


@cache
def _report_missing_selector(pid):
    logger.warning("Device Top-P disabled on pid=%s: compatible DeepSelect library is unavailable.", pid)


def _supported_selector(logits, p):
    if (
        logits.device.type != "npu"
        or logits.dtype != torch.float32
        or logits.shape != (256, _VOCAB)
        or not logits.is_contiguous()
        or p.device != logits.device
        or p.dtype != logits.dtype
        or p.shape != (256,)
        or not p.is_contiguous()
        or torch.compiler.is_compiling()
        or torch.npu.is_current_stream_capturing()
    ):
        return None
    selector = _get_selector()
    if selector is None:
        _report_missing_selector(os.getpid())
        return None
    alignment = selector.get_stride_requirement()[0]
    if logits.data_ptr() % alignment or logits.stride(0) * logits.element_size() % alignment:
        return None
    return selector


def prepare_device_top_p(logits: torch.Tensor, p: torch.Tensor, *, direct: bool = True, diagnostics: bool = False):
    """Produce a tentative dense result and a device scalar. Only the bridge may publish it."""
    selector = _supported_selector(logits, p)
    if selector is None:
        raise ValueError("Unsupported device Top-P inputs, DeepSelect installation or capture mode.")
    return _prepare(logits, p, selector, direct, diagnostics)


def _prepare(logits, p, selector, direct, diagnostics):
    values, ids = selector.topk(logits, _P_ONLY_CAP, sorted=True, indices_type=torch.int32, abort_when_nan_found=False)
    if values.stride(1) != 1:
        values = values.contiguous()
    if ids.stride(1) != 1:
        ids = ids.contiguous()
    maxima = values[:, :1]
    denominator = centered_exp_sum(logits, maxima)
    # Preserve R4's stable shift, exp, FP32 prefix scan and division order exactly.
    cdf = ((values - maxima).exp().cumsum(dim=1) / denominator).contiguous()
    dense, safe_values, safe_ids, safe_p, repair_ids, bad_count, valid = write_candidates(
        logits, values, ids, cdf, p, _CDF_MARGIN, REPAIR_CAP, direct
    )
    if not direct:
        token_ids, _, filtered = _compact_filter(safe_values, safe_ids, None, safe_p)
        dense.scatter_(1, token_ids, filtered)
    repair_logits = logits.index_select(0, repair_ids)
    repaired = torch_npu.npu_top_k_top_p(repair_logits, p=p.index_select(0, repair_ids), k=None)
    dense.index_copy_(0, repair_ids, repaired)
    if diagnostics:
        return dense, bad_count, valid, repair_ids
    return dense, bad_count


def device_top_p(logits, p, select_fallback, *, direct=True):
    """Return the bridge-selected dense mask; bad_count > 32 always selects full native filtering."""
    ready, count = prepare_device_top_p(logits, p, direct=direct)
    return select_fallback(logits, p, ready, count, cap=REPAIR_CAP)


@cache
def _warm_bridge(pid, device, stream_id):
    # ModelRI supports one consumer graph per worker/device on R207. The cache
    # skips this lock after first use, including native-only foreign streams.
    with _bridge_owner_lock:
        key = (pid, device)
        owner = _bridge_owners.get(key)
        if owner is not None:
            return owner[1] if owner[0] == stream_id else None
        select = _initialize_bridge(pid, device, stream_id)
        if select is not None:
            _bridge_owners[key] = (stream_id, select)
        return select


def _initialize_bridge(pid, device, stream_id):
    try:
        from modelri_top_p_bridge import select_fallback, warmup

        allocated = warmup(device, cap=REPAIR_CAP)
    except (ImportError, OSError, RuntimeError) as exc:
        logger.warning(
            "Device Top-P bridge warmup failed on pid=%s %s stream=%s; using native filtering: %s",
            pid,
            device,
            stream_id,
            exc,
        )
        return None
    logger.info(
        "Device Top-P bridge warmed on pid=%s %s stream=%s, persistent bytes=%s", pid, device, stream_id, allocated
    )
    return select_fallback


def try_device_top_p(logits, p):
    """R207 A5 V2 entry. Return None only before any candidate filtering is queued."""
    selector = _supported_selector(logits, p)
    if selector is None:
        return None
    stream_id = torch.npu.current_stream(logits.device).stream_id
    bridge = _warm_bridge(os.getpid(), logits.device, stream_id)
    if bridge is None:
        return None
    # Neither an asynchronous launch failure nor a bridge execution error may become a fallback here.
    ready, count = _prepare(logits, p, selector, True, False)
    return bridge(logits, p, ready, count, cap=REPAIR_CAP)
