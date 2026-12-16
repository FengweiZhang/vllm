# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared cache types, configuration values, byte views and allocation."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from typing import Any

import regex as re

from vllm.distributed.kv_transfer.kv_connector.v1.gpu_store.cuda_compat import (
    UniformTypeKVCacheSpecs,
    get_group_layout,
)
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheSpec,
    KVCacheTensor,
)

SpecReuseRules = Mapping[type[KVCacheSpec], bool | Callable[[KVCacheSpec], bool]]


@dataclass(frozen=True)
class CacheReusePolicy:
    spec_reuse_rules: SpecReuseRules
    supported_backends: tuple[str, ...] = ()


@dataclass(frozen=True)
class LayerwiseReuseLayout:
    layers: tuple[int, ...]
    cache_layer_indices: dict[str, int]
    kv_cache_tensors: tuple[KVCacheTensor, ...]
    # Preserve each native physical window, including padding and components.
    cache_view_sizes: dict[str, int]
    # Target layer -> source layers whose saves must finish before buffer reuse.
    # A target may reuse several buffers, e.g. {4: (0, 2)} waits for both saves.
    # Empty saves signal completion independently, so waiting only for the
    # largest source index does not guarantee that earlier saves have finished.
    prefetch_layer_map: dict[int, tuple[int, ...]]
    independent_layers: list[int]
    num_prefetch_layers: int
    reused_cache_names: frozenset[str]
    draft_entry_names: frozenset[str]

    @property
    def has_layer_reuse(self) -> bool:
        return bool(self.prefetch_layer_map)


LAYERWISE_REUSE_BACKING_BYTES = "_layerwise_reuse_backing_bytes"
_LAYERWISE_REUSE_LAYOUT = "_layerwise_reuse_layout"


def get_layerwise_reuse_backing_bytes(config: KVCacheConfig | None) -> int | None:
    transfer_config = getattr(config, "kv_transfer_config", None)
    if transfer_config is None:
        return None
    return transfer_config.kv_connector_extra_config.get(LAYERWISE_REUSE_BACKING_BYTES)


def get_layerwise_reuse_layout(
    config: KVCacheConfig | None,
) -> LayerwiseReuseLayout | None:
    transfer_config = getattr(config, "kv_transfer_config", None)
    if transfer_config is None:
        return None
    return transfer_config.kv_connector_extra_config.get(_LAYERWISE_REUSE_LAYOUT)


_NUM_SHARED_BUFFERS = "layerwise_num_shared_buffers"
_PREFETCH_LAYERS = "layerwise_prefetch_layers"
_INDEPENDENT_LAYERS = "layerwise_independent_layers"
_DEFAULT_MAX_PREFETCH_LAYERS = 8


def get_physical_layer_index(layer_name: str, base_layers: int) -> int:
    match = re.search(
        r"(?:^|\.)mtp(?:\.layers)?\.(\d+)(?:\.|$)",
        layer_name,
    )
    if match:
        return base_layers + int(match.group(1))
    match = re.search(r"layers\.(\d+)", layer_name)
    if match:
        return int(match.group(1))
    match = re.search(r"(\d+)", layer_name)
    return int(match.group(1)) if match else 0


@dataclass(frozen=True)
class LayerwiseCacheConfig:
    num_shared_buffers: int | None
    num_prefetch_layers: int
    independent_layers: list[int]

    @classmethod
    def parse(
        cls,
        num_layers: int,
        extra_config: dict[str, Any] | None = None,
        *,
        stage_layers: Collection[int] | None = None,
    ) -> LayerwiseCacheConfig:
        """Parse model-global layer indices and project them onto the stage, if
        supplied."""
        stage_num_layers = num_layers if stage_layers is None else len(stage_layers)
        shared_buffers_value = (
            extra_config.get(_NUM_SHARED_BUFFERS) if extra_config else None
        )
        num_shared_buffers = None
        if shared_buffers_value is None:
            if num_layers < 1:
                raise ValueError("num_layers must be at least 1")
        else:
            num_shared_buffers = _parse_int_config(
                shared_buffers_value, _NUM_SHARED_BUFFERS
            )
            if num_shared_buffers < 1:
                raise ValueError(f"{_NUM_SHARED_BUFFERS} must be at least 1")

        prefetch_value = extra_config.get(_PREFETCH_LAYERS) if extra_config else None
        if prefetch_value is None:
            num_prefetch_layers = min(
                num_shared_buffers or max(1, stage_num_layers),
                _DEFAULT_MAX_PREFETCH_LAYERS,
            )
        else:
            num_prefetch_layers = _parse_int_config(prefetch_value, _PREFETCH_LAYERS)
            if num_prefetch_layers < 1:
                raise ValueError(f"{_PREFETCH_LAYERS} must be at least 1")

        independent_value = (
            extra_config.get(_INDEPENDENT_LAYERS) if extra_config else None
        )
        if independent_value is None:
            layer_indices = [0]
        elif (
            isinstance(independent_value, str)
            and independent_value.strip().lower() == "all"
        ):
            layer_indices = list(range(num_layers))
        elif isinstance(independent_value, list):
            layer_indices = [
                _parse_int_config(index, _INDEPENDENT_LAYERS)
                for index in independent_value
            ]
        else:
            raise TypeError(
                f"{_INDEPENDENT_LAYERS} must be a list of integers or 'all'"
            )

        normalized_indices = set()
        for layer_index in layer_indices:
            if layer_index < 0:
                layer_index += num_layers
            if layer_index < 0 or layer_index >= num_layers:
                raise ValueError(
                    f"{_INDEPENDENT_LAYERS} contains out-of-range layer index "
                    f"{layer_index}; valid range is [0, {num_layers - 1}]"
                )
            normalized_indices.add(layer_index)
        if stage_layers is not None:
            normalized_indices.intersection_update(stage_layers)
        independent_layers = sorted(normalized_indices)

        return cls(
            num_shared_buffers=num_shared_buffers,
            num_prefetch_layers=num_prefetch_layers,
            independent_layers=independent_layers,
        )


def has_shared_kv_sources(vllm_config: Any) -> bool:
    """Identify source sharing from the text-model structure, not its name."""
    model = vllm_config.model_config
    config = getattr(model, "hf_text_config", None) or model.hf_config
    sources = getattr(config, "kv_source_layer_ids", None)
    if not isinstance(sources, (list, tuple)) or not sources:
        return False
    return len(sources) < config.num_hidden_layers


def _parse_int_config(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer, got bool")
    try:
        return int(value)
    except (TypeError, ValueError) as err:
        raise TypeError(f"{name} must be an integer, got {value!r}") from err


def get_layerwise_kv_cache_specs(
    kv_cache_config: KVCacheConfig,
) -> dict[str, KVCacheSpec]:
    """Expand group specs into a cache spec for every logical layer."""
    layer_specs: dict[str, KVCacheSpec] = {}
    for group in kv_cache_config.kv_cache_groups:
        group_spec = get_group_layout(group)
        for layer_name in group.layer_names:
            if isinstance(group_spec, UniformTypeKVCacheSpecs):
                layer_specs[layer_name] = group_spec.kv_cache_specs[layer_name]
            else:
                layer_specs[layer_name] = group_spec
    return layer_specs
