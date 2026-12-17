# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise GPUStore direct lookup and reads with scripted external services."""

from typing import NamedTuple
from unittest.mock import Mock, call

import pytest

from vllm.distributed.kv_transfer.kv_connector.v1.gpu_store.backend.direct_read import (
    DirectReader,
    DirectReadError,
)
from vllm.distributed.kv_transfer.kv_connector.v1.gpu_store.layerwise import (
    pool_scheduler,
)

from .utils import create_request, create_vllm_config, make_kv_cache_config


@pytest.mark.parametrize(
    ("prompt", "resumed", "local", "probes", "expected"),
    [
        (16, False, 0, 0, 0),
        (128, False, 0, 7, 112),
        (128, False, 32, 7, 80),
        (129, False, 0, 8, 128),
        (128, True, 0, 8, 128),
    ],
)
def test_direct_layerwise_excludes_recomputed_block_from_lookup(
    prompt, resumed, local, probes, expected
):
    pytest.importorskip("mooncake.store")
    config = create_vllm_config(
        kv_connector="GPUStoreConnector",
        kv_connector_extra_config={
            "backend": "mooncake",
            "kv_transfer_mode": "tutti_xfer_required",
            "use_layerwise": True,
            "enable_lookup": True,
            "load_async": True,
        },
    )
    cache = make_kv_cache_config(block_size=16)
    cache.hash_block_size = 16
    scheduler = pool_scheduler.LayerwiseKVPoolScheduler(
        config, use_layerwise=True, kv_cache_config=cache
    )
    lookup = Mock(closed=False)
    lookup.lookup_layerwise.side_effect = lambda keys: [True] * len(keys)
    scheduler.client = lookup
    request = create_request(num_tokens=prompt)
    if resumed:
        request.append_output_token_ids(1)

    assert scheduler.get_num_new_matched_tokens(request, local) == (expected, False)
    if not probes:
        assert request.request_id not in scheduler.load_specs
        lookup.lookup_layerwise.assert_not_called()
        return
    assert len(lookup.lookup_layerwise.call_args.args[0]) == probes
    # Session keys come from pool_hit_tokens, not the scheduler's token delta.
    spec = scheduler.load_specs[request.request_id]
    assert spec.pool_hit_tokens == spec.kvpool_cached_tokens == local + expected


class Batch(NamedTuple):
    indices: list[int]


class Plan(NamedTuple):
    batches: list[Batch]
    errors: dict[int, int]


def test_cpu_reassembles_plan_and_rejects_short_reads():
    store = Mock()
    first, second = Batch([3, 0]), Batch([2])
    store.plan_get_batches.return_value = Plan([first, second], {1: -23})
    submit = store.batch_get_into_multi_buffers
    submit.side_effect = [[-714, -714], [4096, 8192], [2048]]
    read = DirectReader(store, "cpu").start(
        ["same", "missing", "short", "same"],
        [[4096], [12288], [16384], [20480]],
        [[8192], [4096], [4096], [4096]],
    )
    assert read.poll() is None
    assert read.poll() == [8192, -23, -1, 4096]
    assert submit.call_args_list == [call(first), call(first), call(second)]
    assert store.plan_get_batches.call_count == 1


@pytest.mark.parametrize(
    ("values", "expected"),
    [([-714, 4096], [-714, 4096]), ([4096], [-1, -1]), ([0, 8192], [-1, -1])],
)
def test_cpu_range_rejects_bad_bytes_without_retry(values, expected):
    store = Mock()
    store.plan_get_batches.return_value = Plan([Batch([0, 1])], {})
    store.batch_get_into_multi_buffer_ranges.return_value = values
    read = DirectReader(store, "cpu").start(
        ["a", "b"], [[4096], [8192]], [[4096], [4096]], [[0], [4096]]
    )
    assert read.poll() == expected


@pytest.mark.parametrize("cancel", [False, True])
def test_gpu_backpressure_drains_accepted_handle(cancel):
    store = Mock()
    first, second = Batch([1]), Batch([0])
    store.plan_get_batches.return_value = Plan([first, second], {})
    submit = store.submit_batch_get_into_multi_buffer_ranges
    a, b = object(), object()
    submit.side_effect = [a, BlockingIOError(), b]
    store.query_batch_get.side_effect = [None, [8192], [4096]]
    reader = DirectReader(store, "gpu")
    read = reader.start(["a", "b"], [[4096], [8192]], [[4096], [8192]], [[0], [4096]])
    assert read.poll() is None
    if cancel:
        read.cancel()
    assert read.poll() is None
    assert read.poll() == ([-1, 8192] if cancel else [4096, 8192])
    queries = [call(a), call(a)] if cancel else [call(a), call(a), call(b)]
    assert store.query_batch_get.call_args_list == queries
    assert reader.stream is not None
    stream = reader.stream.cuda_stream
    batches = [first, second] if cancel else [first, second, second]
    assert submit.call_args_list == [call(batch, stream) for batch in batches]


def test_unknown_dma_completion_stops_future_plans():
    store = Mock()
    store.plan_get_batches.return_value = Plan([Batch([0])], {})
    store.submit_batch_get_into_multi_buffers.return_value = object()
    store.query_batch_get.side_effect = OSError("query failed")
    reader = DirectReader(store, "gpu")
    read = reader.start(["a"], [[4096]], [[4096]])
    assert read.poll() is None
    with pytest.raises(DirectReadError, match="DMA"):
        read.poll()
    assert not reader.can_unregister
    with pytest.raises(DirectReadError, match="DMA"):
        reader.start(["b"], [[4096]], [[4096]])
    assert store.plan_get_batches.call_count == 1


def test_later_plan_error_keeps_prior_dma_registered():
    store = Mock()
    store.plan_get_batches.side_effect = [
        Plan([Batch([0])], {}),
        ValueError("invalid layer"),
    ]
    store.submit_batch_get_into_multi_buffer_ranges.return_value = object()
    store.query_batch_get.side_effect = [None, [4096]]
    reader = DirectReader(store, "gpu")
    first = reader.start(["a"], [[4096]], [[4096]], [[0]])
    assert first.poll() is None
    with pytest.raises(ValueError, match="invalid layer"):
        reader.start(["a"], [[8192]], [[4096]], [[4096]])
    assert not reader.can_unregister
    first.cancel()
    assert first.poll() is None
    assert not reader.can_unregister
    assert first.poll() == [4096]
    assert reader.can_unregister
