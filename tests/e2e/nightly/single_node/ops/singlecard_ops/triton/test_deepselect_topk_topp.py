# SPDX-License-Identifier: Apache-2.0
import runpy
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch_npu

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

try_deepselect_topk_topp = runpy.run_path(
    str(Path(__file__).resolve().parents[7] / "tools/bench_deepselect_topk_topp.py")
)["try_deepselect_topk_topp"]


@pytest.mark.skipif(
    not get_current_hardware_profile().supports(HardwareCapability.DEEPSELECT_TOP_K_TOP_P),
    reason="Requires Ascend 950",
)
def test_native_p_only_mixed_and_fallbacks():
    selector = pytest.importorskip("deep_select")
    x = torch.full((4, 129280), -18.0, device="npu")
    x[:3, :256] = torch.linspace(6, 2, 256, device=x.device)
    p = torch.full((4,), 0.95, dtype=torch.float32, device=x.device)
    for k in (None, torch.full((4,), 64, dtype=torch.int32, device=x.device)):
        if k is not None:
            # Distinct finite candidates through the 2048th element.
            x[:, :2048] = torch.linspace(6, -6, 2048, device=x.device)
        expected = torch_npu.npu_top_k_top_p(x, k=k, p=p)
        got = try_deepselect_topk_topp(x, k, p)
        assert got is not None
        torch.testing.assert_close(got, expected, rtol=0, atol=0)
    with (
        patch.object(torch.npu, "is_current_stream_capturing", return_value=True),
        patch.object(selector, "topk") as spy,
    ):
        assert try_deepselect_topk_topp(x, None, p) is None
        spy.assert_not_called()
    x[0, -1] = torch.nan
    # A NaN outside the high logits must not cause DeepSelect to abort the device.
    assert try_deepselect_topk_topp(x, k, p) is None
    x[0, -1] = -18.0
    k[0] = 2000
    assert try_deepselect_topk_topp(x, k, p) is None


@pytest.mark.skipif(
    not get_current_hardware_profile().supports(HardwareCapability.DEEPSELECT_TOP_K_TOP_P),
    reason="Requires Ascend 950",
)
@pytest.mark.parametrize("offset", [0.0, 100000.0, -100000.0])
def test_native_large_offset_p_only(offset):
    pytest.importorskip("deep_select")
    x = torch.full((1, 129280), offset - 12, dtype=torch.float32, device="npu")
    x[0, :1024] = offset - torch.arange(1024, device=x.device, dtype=torch.float32) / 128
    p = x.new_tensor([0.95])
    ref = torch_npu.npu_top_k_top_p(x, k=None, p=p)
    got = try_deepselect_topk_topp(x, None, p)
    assert got is not None
    torch.testing.assert_close(got, ref, rtol=0, atol=0)
