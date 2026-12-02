import torch
import torch_npu
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p as upstream_filter
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile


def _apply_top_k_top_p_npu(  # type: ignore[misc]
    logits: torch.Tensor,
    k: torch.Tensor | None,
    p: torch.Tensor | None,
    has_topp_only_rows: bool = True,
) -> torch.Tensor:
    # ``has_topp_only_rows`` only selects the split top-p Triton pipeline upstream;
    # the fused operator handles top-p-only rows natively.
    #
    # torch_npu.npu_top_k_top_p calls aclnnApplyTopKTopP.
    # When provided, ``p`` must have the same dtype as ``logits``.
    if k is None and p is None:
        return logits
    return torch_npu.npu_top_k_top_p(logits, k=k, p=p)


def _apply_top_k_top_p_pytorch(
    logits: torch.Tensor,
    k: torch.Tensor | None,
    p: torch.Tensor | None,
    has_topp_only_rows: bool = True,
) -> torch.Tensor:
    """Adapt the upstream reference implementation to the extra top-p flag."""
    return apply_top_k_top_p_pytorch(logits, k=k, p=p)


apply_top_k_top_p = (
    _apply_top_k_top_p_npu
    if get_current_hardware_profile().supports(HardwareCapability.NPU_TOP_K_TOP_P)
    else _apply_top_k_top_p_pytorch
)


def apply_top_k_top_p_v2(logits, k, p, has_topp_only_rows=True):
    # The same upstream shared filter also serves non-V2 callers. Install this
    # wrapper only at the two V2 call sites, including speculative verification.
    if (
        p is not None
        and logits.shape == (256, 129280)
        and get_current_hardware_profile().supports(HardwareCapability.DEEPSELECT_TOP_K_TOP_P)
    ):
        try:
            config = get_ascend_config()
        except RuntimeError:
            # Standalone use before worker initialization keeps the upstream path.
            config = None
        if config is not None and config.enable_device_deepselect_top_p and k is None:
            from vllm_ascend.worker.v2.sample.device_top_p import try_device_top_p

            result = try_device_top_p(logits, p)
            if result is not None:
                return result
    return upstream_filter(logits, k, p, has_topp_only_rows=has_topp_only_rows)
