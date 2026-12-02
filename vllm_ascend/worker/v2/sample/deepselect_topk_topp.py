# SPDX-License-Identifier: Apache-2.0
"""DeepSelect discovery and compact CANN utilities for the A5 device-only Top-P filter."""

import inspect
from functools import lru_cache

import torch_npu

_P_ONLY_CAP = 1024
_VOCAB = 129280
_CDF_MARGIN = 1e-5


@lru_cache(maxsize=1)
def _get_selector():
    try:
        import deep_select

        if callable(getattr(deep_select, "get_stride_requirement", None)) and (
            "abort_when_nan_found" in inspect.signature(deep_select.topk).parameters
        ):
            return deep_select
    except (ImportError, OSError, AttributeError, TypeError, ValueError):
        pass
    return None


def _compact_filter(values, ids, k, p):
    ids, order = ids.sort(dim=1)
    values = values.gather(1, order.long())
    return ids.long(), values, torch_npu.npu_top_k_top_p(values, k=k, p=p)
