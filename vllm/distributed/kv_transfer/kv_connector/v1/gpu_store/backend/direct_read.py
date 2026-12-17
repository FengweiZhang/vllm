# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Progress Mooncake SSD GET plans on the GPUStore receiver."""

from __future__ import annotations

import time
from typing import Any

import torch

# Only pre-launch resource exhaustion permits a retry of the same Store batch.
_REPLICA_BUSY = -714
_MAX_RETRIES = 1000


class DirectReadError(RuntimeError):
    """The Store could not establish that DMA has stopped."""


class DirectReader:
    def __init__(self, store: Any, initiator: str):
        if initiator not in ("cpu", "gpu"):
            raise ValueError(f"Invalid tutti-xfer initiator: {initiator}")
        self.store = store
        self.gpu = initiator == "gpu"
        self.stream = torch.cuda.Stream() if self.gpu else None
        self.failure: DirectReadError | None = None
        # One receiver progresses all layer plans. If it dies between two
        # polls, the Store still owns every accepted, nonterminal handle.
        self._inflight = 0

    @property
    def can_unregister(self) -> bool:
        return self.failure is None and self._inflight == 0

    def start(
        self,
        keys: list[str],
        addrs: list[list[int]],
        sizes: list[list[int]],
        src_offsets: list[list[int]] | None = None,
    ) -> DirectRead:
        if self.failure is not None:
            raise self.failure
        plan = self.store.plan_get_batches(keys, addrs, sizes, src_offsets)
        return DirectRead(self, plan, sizes, src_offsets is not None)

    def read(
        self,
        keys: list[str],
        addrs: list[list[int]],
        sizes: list[list[int]],
        src_offsets: list[list[int]] | None = None,
    ) -> list[int]:
        read = self.start(keys, addrs, sizes, src_offsets)
        while (result := read.poll()) is None:
            time.sleep(0.0001)
        return result


class DirectRead:
    """One whole-block or layer plan, including all its live handles."""

    def __init__(
        self, reader: DirectReader, plan: Any, sizes: list[list[int]], ranged: bool
    ):
        self.reader = reader
        self.expected = [sum(row) for row in sizes]
        self.results = [-1] * len(sizes)
        for i, error in plan.errors.items():
            self.results[i] = error
        self.batches = iter(plan.batches)
        self.batch = next(self.batches, None)
        self.pending: dict[Any, list[int]] = {}
        self.retries = 0
        store = reader.store
        if reader.gpu:
            self.submit = (
                store.submit_batch_get_into_multi_buffer_ranges
                if ranged
                else store.submit_batch_get_into_multi_buffers
            )
        else:
            self.submit = (
                store.batch_get_into_multi_buffer_ranges
                if ranged
                else store.batch_get_into_multi_buffers
            )

    def _record(self, indices: list[int], values: list[int]) -> None:
        if len(values) != len(indices):
            return
        for i, value in zip(indices, values, strict=True):
            if value < 0 or value == self.expected[i] > 0:
                self.results[i] = value

    def cancel(self) -> None:
        """Drop unsent batches, keeping every submitted handle queryable."""
        self.batch = None
        self.batches = iter(())

    def poll(self) -> list[int] | None:
        if self.reader.failure is not None:
            raise self.reader.failure
        try:
            return self._progress()
        except Exception as exc:
            # Never convert an unknown completion into an ordinary cache miss.
            self.reader.failure = DirectReadError("Cannot confirm SSD DMA completion")
            raise self.reader.failure from exc

    def _progress(self) -> list[int] | None:
        for handle, indices in list(self.pending.items()):
            result = self.reader.store.query_batch_get(handle)
            if result is not None:
                self._record(indices, result)
                del self.pending[handle]
                self.reader._inflight -= 1
        while self.batch is not None:
            indices = self.batch.indices
            busy = False
            if self.reader.stream is None:
                values = self.submit(self.batch)
                busy = values == [_REPLICA_BUSY] * len(indices)
                if not busy:
                    self._record(indices, values)
            else:
                try:
                    handle = self.submit(self.batch, self.reader.stream.cuda_stream)
                except BlockingIOError:
                    busy = True
                else:
                    if isinstance(handle, int):
                        self._record(indices, [min(-1, handle)] * len(indices))
                    else:
                        self.pending[handle] = indices
                        self.reader._inflight += 1
            if busy:
                self.retries += 1
                if self.retries <= _MAX_RETRIES:
                    return None
                self._record(indices, [_REPLICA_BUSY] * len(indices))
            self.retries = 0
            self.batch = next(self.batches, None)
        return None if self.pending else self.results
