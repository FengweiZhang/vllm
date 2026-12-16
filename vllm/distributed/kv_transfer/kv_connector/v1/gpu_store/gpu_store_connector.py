# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CUDA port of AscendStoreConnector's single-group Mooncake path."""

from typing import Any

import torch

from vllm.config import KVTransferConfig, VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
)
from vllm.forward_context import ForwardContext
from vllm.v1.attention.backend import AttentionMetadata
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    iter_layer_specs,
)
from vllm.v1.request import Request

from .pool_scheduler import GPUStoreMetadata, KVPoolScheduler
from .pool_worker import KVPoolWorker


class GPUStoreConnector(KVConnectorBase_V1):
    @classmethod
    def supports_sleep_mode(cls, kv_transfer_config: KVTransferConfig) -> bool:
        return False

    @property
    def requires_kv_delivery(self) -> bool:
        return False

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: KVCacheConfig,
    ):
        super().__init__(vllm_config, role, kv_cache_config)
        extra = self._kv_transfer_config.kv_connector_extra_config
        if extra.get("backend", "mooncake") != "mooncake":
            raise ValueError("GPUStoreConnector requires backend=mooncake")
        if extra.get("use_layerwise"):
            raise ValueError("Layerwise support is not enabled")
        if extra.get("load_async") or not extra.get("discard_partial_chunks", True):
            raise ValueError("GPUStore requires synchronous loads and complete blocks")
        if extra.get("layerwise_num_shared_buffers") is not None:
            raise ValueError("GPUStore requires independent layer buffers")
        groups = kv_cache_config.kv_cache_groups
        if (
            len(groups) != 1
            or vllm_config.parallel_config.world_size != 1
            or vllm_config.speculative_config is not None
        ):
            raise ValueError("GPUStore requires one GPU, one group and no speculation")
        spec = groups[0].kv_cache_spec
        if any(
            type(layer) is not FullAttentionSpec or layer.sliding_window is not None
            for layer in iter_layer_specs(spec)
        ):
            raise ValueError("GPUStore requires dense full attention")
        block_size = spec.block_size
        hash_size = kv_cache_config.hash_block_size or block_size
        if block_size % hash_size:
            raise ValueError("Hash granularity must divide GPUStore block size")
        if role == KVConnectorRole.SCHEDULER:
            self.connector_scheduler = KVPoolScheduler(
                vllm_config, block_size, hash_size
            )
        else:
            engine_id = self._kv_transfer_config.engine_id
            assert engine_id is not None
            self.connector_worker = KVPoolWorker(engine_id, kv_cache_config)

    def get_num_new_matched_tokens(
        self, request: Request, num_computed_tokens: int
    ) -> tuple[int, bool]:
        return self.connector_scheduler.get_num_new_matched_tokens(
            request, num_computed_tokens
        )

    def update_state_after_alloc(
        self, request: Request, blocks: KVCacheBlocks, num_external_tokens: int
    ) -> None:
        self.connector_scheduler.update_state_after_alloc(request, num_external_tokens)

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> GPUStoreMetadata:
        return self.connector_scheduler.build_connector_meta(scheduler_output)

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        self.connector_worker.register_kv_caches(kv_caches)

    def handle_preemptions(self, kv_connector_metadata: KVConnectorMetadata) -> None:
        # Fence prior reads of device memory before Core can reuse the blocks.
        self.connector_worker.wait_for_previous_save()

    def start_load_kv(self, forward_context: ForwardContext, **kwargs: Any) -> None:
        metadata = self._get_connector_metadata()
        assert isinstance(metadata, GPUStoreMetadata)
        self.connector_worker.start_load_kv(metadata)

    def wait_for_layer_load(self, layer_name: str) -> None:
        pass

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: AttentionMetadata,
        **kwargs: Any,
    ) -> None:
        pass

    def wait_for_save(self) -> None:
        metadata = self._get_connector_metadata()
        assert isinstance(metadata, GPUStoreMetadata)
        self.connector_worker.wait_for_save(metadata)

    def get_block_ids_with_load_errors(self) -> set[int]:
        worker = self.connector_worker
        invalid, worker.invalid_blocks = worker.invalid_blocks, set()
        return invalid

    def shutdown(self) -> None:
        if self.role == KVConnectorRole.SCHEDULER:
            self.connector_scheduler.lookup.close()
        else:
            self.connector_worker.close()
