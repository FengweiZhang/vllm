# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""AscendStore Mooncake single-group block-key plane and layer hooks."""

from concurrent.futures import Future, wait

import torch

from vllm.logger import init_logger
from vllm.v1.kv_cache_interface import KVCacheConfig

from ..backend.session_tracker import LayerwiseSessionTracker
from ..pool_scheduler import GPUStoreMetadata, ReqMeta
from ..pool_worker import KVPoolWorker
from ..token_database import BlockBatch

logger = init_logger(__name__)


class LayerwiseKVPoolWorker(KVPoolWorker):
    def __init__(self, engine_id: str, cache_config: KVCacheConfig, depth: int):
        super().__init__(engine_id, cache_config, layerwise=True)
        self.num_prefetch_layers = depth
        self.kv_recv_thread = self._transfer_thread("GPUStoreRecv")
        self.sessions = LayerwiseSessionTracker()
        self.active_puts = BlockBatch([], [])
        self.active_loads = BlockBatch([], [])
        self.pending_loads: list[Future] = []
        self.request_ids: set[str] = set()
        self.last_chunks: set[str] = set()

    def _release(self, req_ids: set[str]) -> None:
        keys = self.sessions.release_terminal(req_ids)
        if keys:
            self.m_store.batch_get_end(keys)
        self.request_ids.difference_update(req_ids)

    def _open_layerwise_get_sessions(self, requests: list[ReqMeta]) -> None:
        # The same prefix can have several destinations and one GET session.
        owners: dict[str, set[str]] = {}
        rows: dict[tuple[str, int], None] = {}
        for req in requests:
            entries = self.sessions.prepare_load_entries(req.req_id, req.load_entries)
            for key, index in entries:
                owners.setdefault(key, set()).add(req.req_id)
                rows[key, req.block_ids[index]] = None
        self.active_loads = BlockBatch([], [])
        if not owners:
            return
        keys = list(owners)
        try:
            codes = self.m_store.batch_get_start(keys)
        except Exception:
            released = self.sessions.release_failed_get_attempts(owners)
            if released:
                self.m_store.batch_get_end(released)
            raise
        for key, code in zip(keys, codes, strict=True):
            self.sessions.record_get_result(key, owners[key], succeeded=code == 0)
        if any(codes):
            # A miss after lookup invalidates the affected destination pages.
            failed = {k for k, c in zip(keys, codes, strict=True) if c != 0}
            self.invalid_blocks.update(block for key, block in rows if key in failed)
            rows = {row: None for row in rows if row[0] not in failed}
        self.active_loads = BlockBatch(
            [key for key, _ in rows], [block for _, block in rows]
        )

    def _prepare_single_put_session(self, requests: list[ReqMeta]) -> None:
        sources: dict[str, int] = {}
        for req in requests:
            for key, index in req.save_entries:
                sources.setdefault(key, req.block_ids[index])
        if not sources:
            return
        # Never open a second writer over an already published object.
        batch = self.missing_blocks(BlockBatch(list(sources), list(sources.values())))
        if not batch.keys:
            return
        codes = self.m_store.batch_put_start(batch.keys)
        self.active_puts = batch.select([i for i, c in enumerate(codes) if c == 0])
        if any(codes):
            logger.warning("GPUStore PUT session rejected: %s", codes)
        started = set(self.active_puts.keys)
        for req in requests:
            self.sessions.register_put_keys(
                req.req_id, ((k, i) for k, i in req.save_entries if k in started)
            )

    def prepare_layerwise_step(self, metadata: GPUStoreMetadata) -> None:
        self._release(metadata.retired)
        self.current_layer = 0
        self.pending_loads.clear()
        self.request_ids.update(req.req_id for req in metadata.requests)
        self.last_chunks = {
            req.req_id for req in metadata.requests if req.is_last_chunk
        }
        self._open_layerwise_get_sessions(metadata.requests)
        self._prepare_single_put_session(metadata.requests)
        self.saving = bool(self.active_puts.keys)

    def _load_layer(self, layer: int, gate: Future | None) -> None:
        if gate is not None:
            gate.result().synchronize()
        batch = self.active_loads
        if not batch.keys:
            return
        results = self.m_store.copy_layer(batch, layer, save=False)
        if any(size != self.db.page_size for size in results):
            self.invalid_blocks.update(
                block
                for block, size in zip(batch.block_ids, results, strict=True)
                if size != self.db.page_size
            )
            self.active_loads = batch.select(
                [i for i, size in enumerate(results) if size == self.db.page_size]
            )

    def wait_for_layer_load(self, layer_name: str) -> None:
        layer = self.current_layer
        if self.db.layer_names[layer] != layer_name:
            raise RuntimeError(f"GPUStore unexpected attention layer: {layer_name}")
        if self.active_loads.keys or self.pending_loads:
            # As in AscendStore, only lookahead work waits on the attention
            # entry event. A new gate belongs to each advance of the window.
            gate = Future()
            stop = min(layer + self.num_prefetch_layers + 1, len(self.db.layer_names))
            for index in range(len(self.pending_loads), stop):
                self.pending_loads.append(
                    self.kv_recv_thread.submit(
                        self._load_layer, index, None if index == layer else gate
                    )
                )
            try:
                self.pending_loads[layer].result()
                event = torch.cuda.Event()
                event.record()
                gate.set_result(event)
            except Exception as exc:
                gate.set_exception(exc)
                raise
        if layer == len(self.db.layer_names) - 1:
            self._release(self.last_chunks)

    def _revoke(self, keys: list[str]) -> None:
        if keys:
            self.m_store.batch_revoke(keys)
            self.sessions.revoke_put_keys(keys)

    def _save_layer(self, layer: int, ready: torch.cuda.Event) -> None:
        batch = self.active_puts
        if not batch.keys:
            return
        try:
            ready.synchronize()
            results = self.m_store.copy_layer(batch, layer, save=True)
            if any(size != self.db.page_size for size in results):
                failed = [
                    i for i, size in enumerate(results) if size != self.db.page_size
                ]
                self._revoke(batch.select(failed).keys)
                batch = batch.select(
                    [i for i, size in enumerate(results) if size == self.db.page_size]
                )
                self.active_puts = batch
                logger.warning("GPUStore revoked %d failed layer PUTs", len(failed))
            if layer == len(self.db.layer_names) - 1 and batch.keys:
                codes = self.m_store.batch_commit(batch.keys)
                committed = [
                    key for key, c in zip(batch.keys, codes, strict=True) if c == 0
                ]
                self.sessions.commit_put_keys(committed)
                self.active_puts = BlockBatch([], [])
                self._revoke(
                    [key for key, c in zip(batch.keys, codes, strict=True) if c != 0]
                )
        except Exception:
            pending, self.active_puts = self.active_puts, BlockBatch([], [])
            self._revoke(pending.keys)
            raise

    def save_kv_layer(self, layer_name: str) -> None:
        layer = self.current_layer
        if self.db.layer_names[layer] != layer_name:
            raise RuntimeError(f"GPUStore unexpected save layer: {layer_name}")
        if self.saving:
            ready = torch.cuda.Event()
            ready.record()
            self.pending_saves.append(
                self.kv_send_thread.submit(self._save_layer, layer, ready)
            )
        self.current_layer += 1

    def finish_forward(self) -> None:
        if (
            self.saving or self.pending_loads or self.active_loads.keys
        ) and self.current_layer != len(self.db.layer_names):
            raise RuntimeError("GPUStore did not see every attention layer")

    def close(self) -> None:
        self.kv_recv_thread.shutdown(wait=True)
        wait(self.pending_saves)
        try:
            self._release(self.request_ids.copy())
            self._revoke(self.active_puts.keys)
        finally:
            super().close()
