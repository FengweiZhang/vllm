# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CUDA adaptation of the AscendStore Mooncake block-key backend."""

from collections.abc import Callable

from vllm.distributed.mooncake_store import MooncakeStoreConfig, setup_mooncake_store
from vllm.utils.network_utils import get_ip

from ..token_database import BlockBatch, ChunkedTokenDatabase


class MooncakeBackend:
    def __init__(self, *, scheduler: bool, layerwise: bool):
        from mooncake.store import MooncakeDistributedStore, ReplicateConfig

        config = MooncakeStoreConfig.load_from_config()
        self.store = MooncakeDistributedStore()
        self.replication = ReplicateConfig()
        if scheduler:
            # Lookup only. EngineCore must not initialize CUDA or contribute a pool.
            rc = self.store.setup(
                get_ip(),
                config.metadata_server,
                0,
                0,
                "rpc_only",
                "",
                config.master_server_address,
                tenant_id=config.tenant_id,
            )
            if rc != 0:
                raise RuntimeError(f"Mooncake scheduler setup failed: {rc}")
            return
        if layerwise:
            for method in (
                "batch_put_session_start",
                "batch_put_from_multi_buffer_ranges",
                "batch_put_session_end",
                "batch_put_session_revoke",
                "batch_get_session_start",
                "batch_get_into_multi_buffer_ranges",
                "batch_get_session_end",
            ):
                if not callable(getattr(self.store, method, None)):
                    raise RuntimeError(f"Mooncake layerwise support requires {method}")
        setup_mooncake_store(self.store, config, get_ip())

    def register_buffer(self, db: ChunkedTokenDatabase) -> None:
        self.db = db
        for addr, size in db.regions.items():
            rc = self.store.register_buffer(addr, size)
            if rc != 0:
                raise RuntimeError(f"Mooncake buffer registration failed: {rc}")

    @staticmethod
    def _batch(method: Callable, keys: list[str], *args) -> list[int]:
        results = method(keys, *args)
        if len(results) != len(keys):
            raise RuntimeError(
                f"{method.__name__} returned {len(results)} rows for {len(keys)} keys"
            )
        return results

    def exists(self, keys: list[str]) -> list[int]:
        return self._batch(self.store.batch_is_exist, keys)

    def put(self, batch: BlockBatch) -> list[int]:
        buffers, sizes = self.db.build_addrs(batch)
        return self._batch(
            self.store.batch_put_from_multi_buffers,
            batch.keys,
            buffers,
            sizes,
            self.replication,
        )

    def get(self, batch: BlockBatch) -> list[int]:
        buffers, sizes = self.db.build_addrs(batch)
        return self._batch(
            self.store.batch_get_into_multi_buffers, batch.keys, buffers, sizes
        )

    def batch_put_start(self, keys: list[str]) -> list[int]:
        return self._batch(
            self.store.batch_put_session_start,
            keys,
            [self.db.object_size] * len(keys),
            self.replication,
        )

    def batch_commit(self, keys: list[str]) -> list[int]:
        return self._batch(self.store.batch_put_session_end, keys)

    def batch_revoke(self, keys: list[str]) -> None:
        codes = self._batch(self.store.batch_put_session_revoke, keys)
        if any(codes):
            raise RuntimeError(f"Mooncake PUT revoke failed: {codes}")

    def batch_get_start(self, keys: list[str]) -> list[int]:
        return self._batch(self.store.batch_get_session_start, keys)

    def batch_get_end(self, keys: list[str]) -> None:
        rc = self.store.batch_get_session_end(keys)
        if rc != 0:
            raise RuntimeError(f"Mooncake GET end failed: {rc}")

    def copy_layer(self, batch: BlockBatch, layer_id: int, *, save: bool) -> list[int]:
        buffers, sizes = self.db.build_addrs(batch, layer_id)
        offsets = [[layer_id * self.db.page_size]] * len(batch.keys)
        method = (
            self.store.batch_put_from_multi_buffer_ranges
            if save
            else self.store.batch_get_into_multi_buffer_ranges
        )
        return self._batch(method, batch.keys, buffers, sizes, offsets)

    def close(self) -> None:
        self.store.close()
