# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""AscendStore scheduler for one dense group with independent layer buffers."""

from dataclasses import dataclass, field

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorMetadata
from vllm.logger import init_logger
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.request import Request

from .backend.mooncake_backend import MooncakeBackend
from .lookup_key import LookupKeyClient
from .token_database import BlockBatch, make_block_key

logger = init_logger(__name__)


@dataclass
class RequestTracker:
    request: Request
    block_ids: list[int]
    prefill_end_tokens: int
    num_saved_tokens: int = 0


@dataclass
class ReqMeta:
    req_id: str
    block_ids: list[int]
    load_entries: list[tuple[str, int]]
    save_entries: list[tuple[str, int]]
    is_last_chunk: bool


@dataclass
class GPUStoreMetadata(KVConnectorMetadata):
    loads: BlockBatch = field(default_factory=lambda: BlockBatch([], []))
    saves: BlockBatch = field(default_factory=lambda: BlockBatch([], []))
    requests: list[ReqMeta] = field(default_factory=list)
    retired: set[str] = field(default_factory=set)


class KVPoolScheduler:
    def __init__(self, config: VllmConfig, block_size: int, hash_block_size: int):
        transfer = config.kv_transfer_config
        assert transfer is not None and transfer.engine_id is not None
        extra = transfer.kv_connector_extra_config
        self.use_layerwise = extra.get("use_layerwise", False)
        self.enable_lookup = extra.get(
            "enable_lookup", transfer.kv_role != "kv_consumer"
        )
        self.can_put = transfer.is_kv_producer
        self.save_decode_cache = extra.get("save_decode_cache", False)
        self.model_name = config.model_config.model.rstrip("/").split("/")[-1]
        self.block_size = block_size
        self.hashes_per_block = block_size // hash_block_size
        self.load_specs: dict[str, tuple[int, int]] = {}
        self._request_trackers: dict[str, RequestTracker] = {}
        self.lookup = (
            MooncakeBackend(scheduler=True, layerwise=True)
            if self.use_layerwise
            else LookupKeyClient(transfer.engine_id)
        )

    def _keys(self, request: Request, start: int, end: int) -> list[str]:
        # The chained hash at the end of each transfer block names its prefix.
        scale = self.hashes_per_block
        return [
            make_block_key(self.model_name, h, self.use_layerwise)
            for h in request.block_hashes[(start + 1) * scale - 1 : end * scale : scale]
        ]

    def get_num_new_matched_tokens(
        self, request: Request, num_computed_tokens: int
    ) -> tuple[int, bool]:
        self.load_specs.pop(request.request_id, None)
        if not self.enable_lookup or request.skip_reading_external_kv:
            return 0, False
        # Leave a complete writable page for the final logit token. CUDA writes
        # it before the layer hook, so a full-page GET must never target it.
        count = (request.num_tokens - 1) // self.block_size
        if count * self.block_size <= num_computed_tokens:
            return 0, False
        keys = self._keys(request, 0, count)
        states = self.lookup.exists(keys) if keys else []
        hits = 0
        for state in states:
            if state != 1:
                break
            hits += 1
        hit_tokens = hits * self.block_size
        matched = max(0, hit_tokens - num_computed_tokens)
        if matched:
            self.load_specs[request.request_id] = (num_computed_tokens, hit_tokens)
        logger.debug(
            "GPUStore request=%s hit=%d load=%d",
            request.request_id,
            hit_tokens,
            matched,
        )
        return matched, False

    def update_state_after_alloc(
        self, request: Request, num_external_tokens: int
    ) -> None:
        req_id = request.request_id
        if not num_external_tokens:
            self.load_specs.pop(req_id, None)
        else:
            start, end = self.load_specs[req_id]
            if end - start != num_external_tokens or start % self.block_size:
                raise ValueError("GPUStore requires block-aligned prefix allocation")
        self._request_trackers[req_id] = RequestTracker(request, [], request.num_tokens)

    def _build_req_meta(
        self, meta: GPUStoreMetadata, req_id: str, computed: int, scheduled: int
    ) -> None:
        tracker = self._request_trackers[req_id]
        request = tracker.request
        spec = self.load_specs.pop(req_id, None)
        load_entries = []
        save_entries = []
        if spec is not None:
            first, last = (n // self.block_size for n in spec)
            keys = self._keys(request, first, last)
            if self.use_layerwise:
                load_entries = list(zip(keys, range(first, last), strict=True))
            else:
                meta.loads.keys.extend(keys)
                meta.loads.block_ids.extend(tracker.block_ids[first:last])
            tracker.num_saved_tokens = spec[1]
        decoding = computed >= tracker.prefill_end_tokens
        can_save = self.save_decode_cache if decoding else self.can_put
        # Decode can complete a page with no new block allocation. Limit saves
        # to committed hashes and keep the partial tail for the following step.
        first = tracker.num_saved_tokens // self.block_size
        last = min(
            (computed + scheduled) // self.block_size,
            len(request.block_hashes) // self.hashes_per_block,
        )
        if can_save and spec is None and last > first:
            keys = self._keys(request, first, last)
            if self.use_layerwise:
                save_entries = list(zip(keys, range(first, last), strict=True))
            else:
                meta.saves.keys.extend(keys)
                meta.saves.block_ids.extend(tracker.block_ids[first:last])
            tracker.num_saved_tokens = last * self.block_size
        if load_entries or save_entries:
            meta.requests.append(
                ReqMeta(
                    req_id,
                    tracker.block_ids.copy(),
                    load_entries,
                    save_entries,
                    last >= tracker.prefill_end_tokens // self.block_size,
                )
            )

    def build_connector_meta(self, output: SchedulerOutput) -> GPUStoreMetadata:
        meta = GPUStoreMetadata()
        meta.retired = output.finished_req_ids | (output.preempted_req_ids or set())
        resumed = {req.req_id for req in output.scheduled_new_reqs}
        for req_id in meta.retired - resumed:
            self._request_trackers.pop(req_id, None)
            self.load_specs.pop(req_id, None)
        for req in output.scheduled_new_reqs:
            self._request_trackers[req.req_id].block_ids = list(req.block_ids[0])
            self._build_req_meta(
                meta,
                req.req_id,
                req.num_computed_tokens,
                output.num_scheduled_tokens[req.req_id],
            )
        cached = output.scheduled_cached_reqs
        for i, req_id in enumerate(cached.req_ids):
            delta = cached.new_block_ids[i]
            if delta:
                self._request_trackers[req_id].block_ids.extend(delta[0])
            self._build_req_meta(
                meta,
                req_id,
                cached.num_computed_tokens[i],
                output.num_scheduled_tokens[req_id],
            )
        return meta
