# SPDX-License-Identifier: Apache-2.0
"""Sum exp(logits - the supplied per-row maximum) without materializing a dense workspace."""

from vllm.triton_utils import tl, triton


@triton.jit
def _centered_exp_sum_kernel(
    x,
    maxima,
    partials,
    row_stride: tl.constexpr,
    max_stride: tl.constexpr,
    width: tl.constexpr,
    blocks: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row, part = tl.program_id(0), tl.program_id(1)
    col = part * BLOCK + tl.arange(0, BLOCK)
    valid = col < width
    values = tl.load(x + row * row_stride + col, mask=valid, other=-float("inf"))
    shift = tl.load(maxima + row * max_stride)
    mass = tl.sum(tl.where(valid, tl.exp(values - shift), 0.0), axis=0)
    tl.store(partials + row * blocks + part, mass)


def centered_exp_sum(logits, maxima):
    rows, width = logits.shape
    block = 8192
    blocks = triton.cdiv(width, block)
    partials = logits.new_empty((rows, blocks))
    _centered_exp_sum_kernel[(rows, blocks)](
        logits, maxima, partials, logits.stride(0), maxima.stride(0), width, blocks, BLOCK=block
    )
    return partials.sum(dim=1, keepdim=True)
