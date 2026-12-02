# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
import torch_npu

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.worker.v2.sample.device_top_p import prepare_device_top_p


@pytest.mark.skipif(
    not get_current_hardware_profile().supports(HardwareCapability.DEEPSELECT_TOP_K_TOP_P),
    reason="Requires Ascend 950",
)
@pytest.mark.parametrize("n_bad", [0, 11, 32, 33, 256])
def test_device_top_p_repair_boundary(n_bad):
    pytest.importorskip("deep_select")
    x = torch.full((256, 129280), 99988.0, device="npu")
    x[:, :1024] = 100000.0 - torch.arange(1024, device=x.device) / 128
    bad_ids = torch.arange(256, device=x.device) * 139 % 256
    x[bad_ids[:n_bad]] = 0.0
    p = x.new_full((256,), 0.95)
    ref = torch_npu.npu_top_k_top_p(x, k=None, p=p)
    for direct in (True, False):
        ready, count, valid, repair = prepare_device_top_p(x, p, direct=direct, diagnostics=True)
        assert count.item() == n_bad
        assert len(set(repair.tolist())) == 32
        assert (~valid[repair]).sum().item() == min(32, n_bad)
        # Separate bridge/post-selection validation is run with the actual ModelRI package by the A5 benchmark.
        if n_bad <= 32:
            assert torch.equal(ref.view(torch.int32), ready.view(torch.int32))
        else:
            assert not torch.equal(ref.view(torch.int32), ready.view(torch.int32))
