# SPDX-License-Identifier: Apache-2.0
import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.worker.v2.sample import apply_top_k_top_p as dispatch
from vllm_ascend.worker.v2.sample import device_top_p as r5


def test_warmup_is_cached_per_worker_device_stream(monkeypatch):
    bridge = SimpleNamespace(select_fallback=Mock(), warmup=Mock(return_value=10))
    monkeypatch.setitem(sys.modules, "modelri_top_p_bridge", bridge)
    monkeypatch.setattr(r5, "_bridge_owners", {})
    r5._warm_bridge.cache_clear()
    try:
        for key in ((1, "npu:0", 0), (1, "npu:0", 0), (1, "npu:1", 0), (2, "npu:0", 0)):
            assert r5._warm_bridge(*key) is bridge.select_fallback
        assert r5._warm_bridge(1, "npu:0", 2) is None
        assert bridge.warmup.call_count == 3
        bridge.warmup.side_effect = RuntimeError("no branch support")
        for _ in range(2):
            assert r5._warm_bridge(3, "npu:0", 0) is None
        assert bridge.warmup.call_count == 4
        bridge.warmup.side_effect = None
        assert r5._warm_bridge(3, "npu:0", 5) is bridge.select_fallback
        assert bridge.warmup.call_count == 5
    finally:
        r5._warm_bridge.cache_clear()


def test_foreign_consumer_stream_never_submits_candidate(monkeypatch):
    monkeypatch.setattr(r5, "_bridge_owners", {})
    hook = Mock()
    monkeypatch.setattr(r5, "_initialize_bridge", hook)
    begin = Barrier(2)

    def attempt(stream_id):
        begin.wait(timeout=5)
        return r5._warm_bridge(1, torch.device("cpu"), stream_id)

    r5._warm_bridge.cache_clear()
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(attempt, [7, 8]))
        assert results.count(hook.return_value) == 1 and results.count(None) == 1
        hook.assert_called_once()
        foreign = 7 + results.index(None)
        monkeypatch.setattr(r5.os, "getpid", lambda: 1)
        monkeypatch.setattr(r5, "_supported_selector", Mock(return_value=object()))
        monkeypatch.setattr(torch.npu, "current_stream", Mock(return_value=SimpleNamespace(stream_id=foreign)))
        prepare = Mock()
        monkeypatch.setattr(r5, "_prepare", prepare)
        assert r5.try_device_top_p(torch.empty(1), torch.empty(1)) is None
        prepare.assert_not_called()
        hook.assert_called_once()
    finally:
        r5._warm_bridge.cache_clear()


def test_runtime_errors_after_submission_propagate(monkeypatch):
    monkeypatch.setattr(r5, "_supported_selector", Mock(return_value=object()))
    monkeypatch.setattr(torch.npu, "current_stream", Mock(return_value=SimpleNamespace(stream_id=7)))
    failing = Mock(side_effect=RuntimeError("model execute failed"))
    monkeypatch.setattr(r5, "_warm_bridge", Mock(return_value=failing))
    monkeypatch.setattr(r5, "_prepare", Mock(return_value=(object(), object())))
    with pytest.raises(RuntimeError, match="model execute failed"):
        r5.try_device_top_p(torch.empty(1), torch.empty(1))


def test_r5_only_dispatches_p_only_and_warmup_failure_uses_upstream(monkeypatch):
    hw = Mock()
    hw.supports.return_value = True
    monkeypatch.setattr(dispatch, "get_current_hardware_profile", lambda: hw)
    monkeypatch.setattr(
        dispatch,
        "get_ascend_config",
        lambda: SimpleNamespace(enable_device_deepselect_top_p=True),
    )
    full = Mock()
    route = Mock(return_value=None)
    monkeypatch.setattr(dispatch, "upstream_filter", full)
    monkeypatch.setattr(r5, "try_device_top_p", route)
    x, p, k = (
        torch.empty((256, 129280), device="meta"),
        torch.empty(256, device="meta"),
        torch.empty(256, device="meta"),
    )
    assert dispatch.apply_top_k_top_p_v2(x, None, p) is full.return_value
    route.assert_called_once_with(x, p)
    assert dispatch.apply_top_k_top_p_v2(x, k, p) is full.return_value
    assert dispatch.apply_top_k_top_p_v2(x[:4], None, p[:4]) is full.return_value
    assert route.call_count == 1
