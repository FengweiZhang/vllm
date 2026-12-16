# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""AscendStore single-group wire keys and CUDA page descriptors."""

from dataclasses import dataclass

import numpy as np
import torch

from vllm.model_executor.models.utils import extract_layer_index


def make_block_key(model_name: str, block_hash: bytes, layerwise: bool) -> str:
    # AscendStore's Mooncake layerwise and bulk protocols use separate keys.
    if layerwise:
        return f"{model_name}@{block_hash.hex()}@0"
    return (
        f"{model_name}@dcp:0@head_or_tp_rank:0@pp_rank:0@group:0"
        f"@cache_role:kv@cache_family:default@{block_hash.hex()}"
    )


@dataclass
class BlockBatch:
    keys: list[str]
    block_ids: list[int]

    def select(self, indices: list[int]) -> "BlockBatch":
        return BlockBatch(
            [self.keys[i] for i in indices], [self.block_ids[i] for i in indices]
        )


class ChunkedTokenDatabase:
    """Map manager blocks to dense per-layer CUDA pages in execution order.

    The worker passes [B,H,N,C] views. K and V are already packed into a
    CUDA page, so one range per layer covers both. Registration is per storage.
    """

    def __init__(self, kv_caches: dict[str, torch.Tensor], num_blocks: int):
        self.layer_names = sorted(kv_caches, key=extract_layer_index)
        self.regions: dict[int, int] = {}
        self.num_blocks = num_blocks
        bases = []
        strides = []
        sizes = []
        for name in self.layer_names:
            cache = kv_caches[name]
            if cache.ndim != 4 or cache.shape[0] % num_blocks:
                raise ValueError(f"Expected CUDA [B,H,N,C] KV pages for {name}")
            ratio = cache.shape[0] // num_blocks
            page = cache[:ratio]
            if not (page.is_contiguous() or page.transpose(1, 2).is_contiguous()):
                raise ValueError(f"GPUStore needs dense pages for {name}, use LBNHC")
            bases.append(cache.data_ptr())
            strides.append(cache.stride(0) * cache.element_size() * ratio)
            sizes.append(page.nbytes)
            storage = cache.untyped_storage()
            self.regions[storage.data_ptr()] = storage.nbytes()
        if len(set(bases)) != len(bases) or len(set(sizes)) != 1:
            raise ValueError("GPUStore requires independent, uniform KV layers")
        self.page_size = sizes[0]
        self.object_size = sum(sizes)
        self._bases = np.asarray(bases, dtype=np.int64)
        self._strides = np.asarray(strides, dtype=np.int64)

    def build_addrs(self, batch: BlockBatch, layer_id: int | None = None):
        """Vectorized LayerBatchBuilder.build_addrs for a single dense group."""
        ids = np.asarray(batch.block_ids, dtype=np.int64)
        if (
            len(ids) != len(batch.keys)
            or np.any(ids < 0)
            or np.any(ids >= self.num_blocks)
        ):
            raise ValueError("Invalid GPUStore transfer block table")
        layers = slice(None) if layer_id is None else slice(layer_id, layer_id + 1)
        bases = self._bases[layers]
        addresses = (bases + ids[:, None] * self._strides[layers]).tolist()
        sizes = [[self.page_size] * len(bases)] * len(ids)
        return addresses, sizes
