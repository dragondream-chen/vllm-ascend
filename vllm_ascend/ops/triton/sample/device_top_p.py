# SPDX-License-Identifier: Apache-2.0
"""Validate and sanitize fixed-size nucleus candidates without a device-to-host read."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _guard_top_p_rows(
    logits,
    values,
    ids,
    cdf,
    p,
    adjusted,
    clean_values,
    clean_ids,
    clean_p,
    valid,
    dense,
    VALUE_STRIDE: tl.constexpr,
    ID_STRIDE: tl.constexpr,
    WIDTH: tl.constexpr,
    CAP: tl.constexpr,
    MARGIN: tl.constexpr,
    DIRECT: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, CAP)
    score_row = values + row * VALUE_STRIDE
    scores = tl.load(score_row + col)
    tokens = tl.load(ids + row * ID_STRIDE + col)
    cdf_row = cdf + row * CAP
    cumulative = tl.load(cdf_row + col)
    mass = tl.load(cdf_row + CAP - 1)
    prob = tl.load(p + row)
    cut = tl.minimum(tl.sum((cumulative < prob).to(tl.int32), 0), CAP - 1)
    prev = tl.maximum(cut - 1, 0)
    nxt = tl.minimum(cut + 1, CAP - 1)
    score = tl.load(score_row + cut)
    prior_cdf = tl.where(cut > 0, tl.load(cdf_row + prev), 0.0)
    finite = (scores > -float("inf")) & (scores < float("inf"))
    eligible = (
        (prob > 0.0)
        & (prob < 1.0)
        & (mass < float("inf"))
        & (mass > prob + MARGIN)
        & (tl.min((finite & (tokens >= 0) & (tokens < WIDTH)).to(tl.int32), 0) == 1)
        & ((cut == 0) | (score != tl.load(score_row + prev)))
        & (cut < CAP - 1)
        & (score != tl.load(score_row + nxt))
        & (prob - prior_cdf > MARGIN)
        & (tl.load(cdf_row + cut) - prob > MARGIN)
    )
    if DIRECT:
        keep = eligible & (col <= cut)
        safe_id = tl.where((tokens >= 0) & (tokens < WIDTH), tokens, 0)
        offsets = row * WIDTH + safe_id
        # Load original bits, including signed zero, for accepted vocabulary positions.
        original = tl.load(logits + offsets, mask=keep, other=0)
        tl.store(dense + offsets, original, mask=keep)
    else:
        # CANN sees a valid compact problem even when DeepSelect returns NaN sentinels.
        tl.store(clean_values + row * CAP + col, tl.where(eligible, scores, 0.0))
        tl.store(clean_ids + row * CAP + col, tl.where(eligible, tokens, col))
        tl.store(clean_p + row, tl.where(eligible, tl.load(adjusted + row), 0.5))
    tl.store(valid + row, eligible)


@triton.jit
def _pick_repair_rows(valid, repair, count, ROWS: tl.constexpr, LIMIT: tl.constexpr):
    row = tl.arange(0, ROWS)
    bad = (tl.load(valid + row) == 0).to(tl.int32)
    num_bad = tl.sum(bad, 0)
    prefix = tl.cumsum(bad, 0)
    # Unique partition: invalid rows first, then enough distinct valid fillers.
    rank = tl.where(bad == 1, prefix - 1, num_bad + row - prefix)
    tl.store(repair + rank, row.to(tl.int64), mask=rank < LIMIT)
    tl.store(count, num_bad)


def write_candidates(logits, values, ids, cdf, p, margin, repair_count, direct):
    rows, cap = values.shape
    dense = torch.full_like(logits, -torch.inf)
    if direct:
        clean_values, clean_ids, clean_p, adjusted = values, ids, p, p
    else:
        clean_values = torch.empty((rows, cap), dtype=values.dtype, device=values.device)
        clean_ids = torch.empty((rows, cap), dtype=ids.dtype, device=values.device)
        clean_p = torch.empty_like(p)
        adjusted = p / cdf[:, -1]
    valid = torch.empty(rows, device=p.device, dtype=torch.bool)
    _guard_top_p_rows[(rows,)](
        logits,
        values,
        ids,
        cdf,
        p,
        adjusted,
        clean_values,
        clean_ids,
        clean_p,
        valid,
        dense,
        values.stride(0),
        ids.stride(0),
        logits.shape[1],
        cap,
        margin,
        DIRECT=direct,
        enable_fp_fusion=False,
    )
    repair_ids = torch.empty(repair_count, device=p.device, dtype=torch.int64)
    bad_count = torch.empty((), device=p.device, dtype=torch.int32)
    _pick_repair_rows[(1,)](valid, repair_ids, bad_count, ROWS=rows, LIMIT=repair_count)
    return dense, clean_values, clean_ids, clean_p, repair_ids, bad_count, valid
