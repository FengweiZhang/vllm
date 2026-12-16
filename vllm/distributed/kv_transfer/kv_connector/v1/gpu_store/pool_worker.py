# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""AscendStore whole-block path with synchronous GET and queued CUDA PUT."""

from concurrent.futures import Future, ThreadPoolExecutor

import torch

from vllm.logger import init_logger
from vllm.v1.kv_cache_interface import KVCacheConfig

from .backend.mooncake_backend import MooncakeBackend
from .lookup_key import LookupKeyServer
from .pool_scheduler import GPUStoreMetadata
from .token_database import BlockBatch, ChunkedTokenDatabase

logger = init_logger(__name__)


class KVPoolWorker:
    def __init__(
        self, engine_id: str, cache_config: KVCacheConfig, *, layerwise: bool = False
    ):
        self.cache_config = cache_config
        self.m_store = MooncakeBackend(scheduler=False, layerwise=layerwise)
        self.lookup = None if layerwise else LookupKeyServer(engine_id, self.m_store)
        self.device = torch.cuda.current_device()
        self.kv_send_thread = self._transfer_thread("GPUStoreSend")
        self.pending_saves: list[Future] = []
        self.invalid_blocks: set[int] = set()

    def _transfer_thread(self, name: str) -> ThreadPoolExecutor:
        # A single FIFO consumer per direction, with the worker CUDA device.
        return ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix=name,
            initializer=torch.cuda.set_device,
            initargs=(self.device,),
        )

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        if any(not cache.is_cuda for cache in kv_caches.values()):
            raise ValueError("GPUStore requires CUDA KV buffers")
        self.db = ChunkedTokenDatabase(kv_caches, self.cache_config.num_blocks)
        self.m_store.register_buffer(self.db)
        logger.info(
            "GPUStore registered %d layers, %d bytes per layer per block",
            len(self.db.layer_names),
            self.db.page_size,
        )

    def wait_for_previous_save(self) -> None:
        pending, self.pending_saves = self.pending_saves, []
        for task in pending:
            task.result()

    def start_load_kv(self, metadata: GPUStoreMetadata) -> None:
        batch = metadata.loads
        if not batch.keys:
            return
        # Fence device initialization/zeroing before the Store writes pages.
        torch.cuda.current_stream().synchronize()
        results = self.m_store.get(batch)
        self.invalid_blocks.update(
            block
            for block, size in zip(batch.block_ids, results, strict=True)
            if size != self.db.object_size
        )

    def missing_blocks(self, batch: BlockBatch) -> BlockBatch:
        # One writer per object, including when a batch shares a prompt.
        first = {}
        for i, key in enumerate(batch.keys):
            first.setdefault(key, i)
        states = self.m_store.exists(list(first))
        return batch.select(
            [
                index
                for index, state in zip(first.values(), states, strict=True)
                if state == 0
            ]
        )

    def _save_batch(self, batch: BlockBatch, ready: torch.cuda.Event) -> None:
        missing = self.missing_blocks(batch)
        if missing.keys:
            ready.synchronize()
            results = self.m_store.put(missing)
            if any(code < 0 for code in results):
                logger.warning("GPUStore PUT failed: %s", results)

    def wait_for_save(self, metadata: GPUStoreMetadata) -> None:
        if metadata.saves.keys:
            ready = torch.cuda.Event()
            ready.record()
            self.pending_saves.append(
                self.kv_send_thread.submit(self._save_batch, metadata.saves, ready)
            )

    def close(self) -> None:
        if self.lookup is not None:
            self.lookup.close()
        self.kv_send_thread.shutdown(wait=True)
        try:
            self.wait_for_previous_save()
        finally:
            self.m_store.close()
