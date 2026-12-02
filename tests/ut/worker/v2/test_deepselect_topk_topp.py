# SPDX-License-Identifier: Apache-2.0
import runpy
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from vllm_ascend.worker.v2.sample import apply_top_k_top_p as dispatch

opt = SimpleNamespace(
    **runpy.run_path(str(Path(__file__).resolve().parents[4] / "tools/bench_deepselect_topk_topp.py"))
)


class TestDeepSelectTopP(unittest.TestCase):
    def test_p_only_invariant_to_large_exact_offsets(self):
        base = torch.full((1, 129280), -12.0)
        base[0, :1024] = -torch.arange(1024) / 128
        x = base + torch.tensor([0.0, 100000.0, -100000.0])[:, None]
        v, ids = x.topk(1024, sorted=True)
        p = torch.full((3,), 0.95)
        valid, adjusted = opt._p_only_eligibility(x, v, ids, p)
        self.assertTrue(valid.all())
        ref_mass = base[0, :1024].double().exp().sum() / base.double().exp().sum()
        torch.testing.assert_close(adjusted.double(), p.double() / ref_mass, rtol=1e-6, atol=1e-7)
        retained = ((v - v[:, :1]).double().softmax(1).cumsum(1) < adjusted[:, None]).sum(1) + 1
        self.assertEqual(retained.tolist(), [399, 399, 399])
        # The finite-k check already subtracts the per-row maximum before exponentiating.
        v2 = -torch.arange(2048).float().unsqueeze(0) / 128 + torch.tensor([0.0, 100000.0, -100000.0])[:, None]
        self.assertTrue(
            opt._eligible_rows(v2, torch.arange(2048).expand(3, -1), torch.full((3,), 1024), p, 129280).all()
        )

    def test_worker_dispatch_limits_deepselect_to_measured_shape(self):
        for shape, expected_fast in (((4, 129280), False), ((256, 129280), True), ((256, 65536), False)):
            with (
                self.subTest(shape=shape),
                patch.object(dispatch, "get_current_hardware_profile") as hw,
                patch.object(dispatch, "get_ascend_config") as config,
                patch.object(dispatch, "upstream_filter") as full,
                patch("vllm_ascend.worker.v2.sample.device_top_p.try_device_top_p") as fast,
            ):
                hw.return_value.supports.return_value = True
                config.return_value.enable_device_deepselect_top_p = True
                x = torch.empty(shape, device="meta")
                p = torch.empty(shape[0], device="meta")
                result = dispatch.apply_top_k_top_p_v2(x, None, p, has_topp_only_rows=True)
                if expected_fast:
                    fast.assert_called_once_with(x, p)
                    full.assert_not_called()
                    self.assertIs(result, fast.return_value)
                else:
                    full.assert_called_once_with(x, None, p, has_topp_only_rows=True)
                    fast.assert_not_called()
                    self.assertIs(result, full.return_value)

    def test_p_only_mass_and_guard(self):
        # The long tail outside the cap has nonzero probability.
        x = torch.zeros(4, 4096)
        x[:, :256] = torch.linspace(7, 3, 256)
        x[1].zero_()
        x[2, :512] = 5
        v, ids = x.topk(1024, sorted=True)
        cdf = (v - x.logsumexp(1, keepdim=True)).exp().cumsum(1)
        p = torch.tensor([0.75, 0.95, 0.6, cdf[3, 70]])
        good, scaled = opt._p_only_eligibility(x, v, ids, p)
        self.assertEqual(good.tolist(), [True, False, False, False])
        expected = p[0] * x[0].double().exp().sum() / v[0].double().exp().sum()
        torch.testing.assert_close(scaled[0].double(), expected, rtol=1e-6, atol=1e-7)
        ids[0, 0] = 0x3F3F3F3F
        self.assertFalse(opt._p_only_eligibility(x, v, ids, p)[0][0].item())

    def test_half_fallback_and_mixed_dense_scatter(self):
        def native(rows, *, p, k):
            order = rows.argsort(dim=1, descending=True, stable=True)
            v = rows.gather(1, order)
            before = torch.nn.functional.pad(v.softmax(1).cumsum(1)[:, :-1], (1, 0))
            return torch.empty_like(rows).scatter_(1, order, v.masked_fill(before >= p[:, None], -torch.inf))

        x = torch.zeros(4, 4096)
        x[:3, :256] = torch.linspace(7, 3, 256)
        p = torch.full((4,), 0.75)
        v, ids = x.topk(1024, sorted=True)
        with patch.object(opt.torch_npu, "npu_top_k_top_p", side_effect=native):
            actual = opt._p_only(x, v, ids, p)
            torch.testing.assert_close(actual, native(x, p=p, k=None), rtol=0, atol=0)
            self.assertIsNone(opt._p_only(x[2:], v[2:], ids[2:], p[2:]))

    def test_finite_k_cap_tie_invalid_rows_and_nucleus_margin(self):
        values = torch.linspace(2, -2, 2048).repeat(7, 1)
        ids = torch.arange(2048).repeat(7, 1)
        k = torch.tensor([1024, 16, 0, 1025, 16, 16, 16])
        p = torch.ones(7)
        values[1, 15:] = values[1, 15].item()
        ids[4, 0] = 0x3F3F3F3F
        values[5, 0] = float("inf")
        p[6] = values[6, :16].softmax(0)[:9].sum()
        self.assertEqual(
            opt._eligible_rows(values, ids, k, p, 129280).tolist(), [True, False, False, False, False, False, False]
        )
