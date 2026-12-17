# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise the real GPUStore plan driver with a scripted external Store."""

from typing import NamedTuple
from unittest.mock import Mock, call

import pytest

from vllm.distributed.kv_transfer.kv_connector.v1.gpu_store.backend.direct_read import (
    DirectReader,
    DirectReadError,
)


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
