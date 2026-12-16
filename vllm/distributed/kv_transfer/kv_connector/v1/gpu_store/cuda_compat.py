# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""AscendStore helpers mapped to this checkout's CUDA and cache APIs."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from pydantic import TypeAdapter

from vllm.config import (
    ParallelConfig,
    VllmConfig,
    get_current_vllm_config,
    get_current_vllm_config_or_none,
)
from vllm.distributed.parallel_state import get_dcp_group, get_world_group
from vllm.model_executor.models.utils import extract_layer_index
from vllm.v1.kv_cache_interface import (
    CircularBufferSpec,
    KVCacheSpec,
    KVCacheTensor,
    MambaSpec,
)
from vllm.v1.kv_cache_interface import FullAttentionSpec as FullAttentionSpec
from vllm.v1.kv_cache_interface import KVCacheGroupSpec as KVCacheGroupSpec
from vllm.v1.kv_cache_interface import RSWASpec as RSWASpec
from vllm.v1.kv_cache_interface import SlidingWindowSpec as SlidingWindowSpec
from vllm.v1.kv_cache_interface import (
    UniformTypeKVCacheSpecs as UniformTypeKVCacheSpecs,
)
from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import (
    get_eagle3_aux_layers_from_config,
)

KV_CACHE_BUFFER_ALIGNMENT = 1


def range_debug_enabled() -> bool:
    config = get_current_vllm_config_or_none()
    return bool(config and config.additional_config.get("kv_pool_range_debug", False))


def vllm_version_is(version: str) -> bool:
    # AscendStore selects the KVCacheGroupSpec and KVCacheGroup API lanes
    # using the release version. Source trees can use a different wheel.
    return version == "0.34.0" and "kv_cache_spec" in KVCacheGroupSpec.__annotations__


def get_group_layout(group: KVCacheGroupSpec) -> KVCacheSpec:
    return group.kv_cache_spec


def get_group_layer_layouts(
    group: KVCacheGroupSpec, *, excluded_layers: Collection[str] = ()
) -> dict[str, KVCacheSpec]:
    spec = get_group_layout(group)
    names = (name for name in group.layer_names if name not in excluded_layers)
    if isinstance(spec, UniformTypeKVCacheSpecs):
        return {name: spec.kv_cache_specs[name] for name in names}
    return dict.fromkeys(names, spec)


@dataclass(kw_only=True)
class AlignedKVCacheTensor(KVCacheTensor):
    """Allocator padding carried explicitly through copies of the base descriptor."""

    logical_size: int
    alignment: int


def is_circular_kv_cache_spec(kv_cache_spec: KVCacheSpec) -> bool:
    """Resolve the fixed-block addressing capability through grouped specs."""
    if isinstance(kv_cache_spec, UniformTypeKVCacheSpecs):
        specs = tuple(kv_cache_spec.kv_cache_specs.values())
        return bool(specs) and all(is_circular_kv_cache_spec(spec) for spec in specs)
    return isinstance(kv_cache_spec, CircularBufferSpec) or getattr(
        kv_cache_spec, "is_circular", False
    )


def is_prefix_cacheable(kv_cache_spec: KVCacheSpec) -> bool:
    """Resolve cacheability through uniform wrappers.

    ``prefix_cacheable`` is the upstream API on the lanes that define it; the
    release lane predates it, so an unset attribute means cacheable.
    """
    if isinstance(kv_cache_spec, UniformTypeKVCacheSpecs):
        return all(
            is_prefix_cacheable(spec) for spec in kv_cache_spec.kv_cache_specs.values()
        )
    return bool(getattr(kv_cache_spec, "prefix_cacheable", True)) and bool(
        getattr(kv_cache_spec, "participates_in_prefix_caching", True)
    )


BOUNDED_REPLAY_ARCHITECTURES = frozenset(
    {
        "DeepseekV41ForCausalLM",  # this repository's registry key
        "DeepseekV41ForConditionalGeneration",  # the VL spelling
    }
)


def supports_bounded_replay(model_config: Any) -> bool:
    """Whether this model is one the feature was written for."""
    architectures = getattr(model_config, "architectures", None) or ()
    return any(
        architecture in BOUNDED_REPLAY_ARCHITECTURES for architecture in architectures
    )


def requires_padded_page_layout(kv_cache_specs: Iterable[KVCacheSpec]) -> bool:
    """Whether state caches advance by a padded page size shared with attention.

    Ascend mixed pools can bind one physical page to both an attention cache and a
    recurrent state cache. The attention side of such a pool is addressed by an explicit
    physical block stride (``indexes_kv_by_block_stride``) and the state caches are
    padded to that same page size, so every view over the shared page has to advance by
    the padded page size: otherwise a state update for one scheduler block ID would land
    in the pages owned by another block ID.

    The capability belongs to the pool rather than to a single spec, because hybrid
    models also pad Mamba pages through ``cache_config.mamba_page_size_padded`` while
    keeping the packed contiguous state layout, so padding alone does not require this
    layout.
    """
    specs = list(kv_cache_specs)
    state_specs = [spec for spec in specs if isinstance(spec, MambaSpec)]
    if not state_specs:
        return False
    if not any(
        getattr(spec, "page_size_padded", None) is not None for spec in state_specs
    ):
        return False
    return any(getattr(spec, "indexes_kv_by_block_stride", False) for spec in specs)


def get_decode_context_model_parallel_world_size() -> int:
    """Return DCP world size (v0.21.0 helper removed on vLLM main)."""
    return get_dcp_group().world_size


def get_decode_context_model_parallel_rank() -> int:
    """Return DCP rank within group (v0.21.0 helper removed on vLLM main)."""
    return get_dcp_group().rank_in_group


def get_global_rank(parallel_config: ParallelConfig | None = None) -> int:
    """Return a globally unique rank for the current worker across all parallel
     dimensions (TP/PP/CP/DP), compatible with both dense and MoE models.

     vLLM does not expose a single ready-to-use cross-DP global rank:
       - For dense models each DP rank is launched as an independent DP=1 engine,
         so ``data_parallel_rank`` is reset to 0 and ``get_world_group()`` only
         spans one replica (``rank_in_group`` is the local rank in the replica).
       - For MoE DP / external_launcher the world group spans all DP ranks, so
         ``rank_in_group`` already encodes the DP offset.

     ``data_parallel_index`` always keeps the true DP rank (it is never reset),
     and ``rank_in_group % replica_size`` yields the local rank within a replica
     in both cases, so the formula below is correct everywhere. It mirrors vLLM's
     own ``data_parallel_rank * world_size + rank`` (see
     vllm/distributed/parallel_state.py).

    Note: DCP (decode context parallel) reuses the TP NPUs and EP overlays
    TP/DP, so neither adds new ranks and they are intentionally excluded from
    ``replica_size``.
    """
    if parallel_config is None:
        parallel_config = get_current_vllm_config().parallel_config
    # Number of NPUs in a single DP replica (TP * PP * prefill-CP).
    replica_size = (
        parallel_config.tensor_parallel_size
        * parallel_config.pipeline_parallel_size
        * parallel_config.prefill_context_parallel_size
    )
    rank_in_replica = get_world_group().rank_in_group % replica_size
    return parallel_config.data_parallel_index * replica_size + rank_in_replica


def extract_dsv4_layer_index(config: Any, layer_name: str) -> int:
    """Extract DSV4 index for config per-layer arrays.

    Runtime module names keep their original MTP namespace, e.g. ``mtp.0``.
    When indexing config-level arrays such as ``compress_ratios``, MTP layers
    are addressed after the main model layers.
    """
    from vllm.model_executor.models.utils import extract_layer_index

    layer_idx = extract_layer_index(layer_name)
    # TODO(zzzzwwjj): the layer idx of mtp should be aligned with vLLM
    if ".mtp." in f".{layer_name}." and layer_idx < config.num_hidden_layers:
        return config.num_hidden_layers + layer_idx
    return layer_idx


def get_dsv4_compress_ratio(config: Any, layer_idx: int) -> int:
    """Return DSV4 compress ratio, treating unspecified MTP layers as dense."""
    compress_ratios = getattr(config, "compress_ratios", None)
    if compress_ratios is None or layer_idx >= len(compress_ratios):
        return 0
    return compress_ratios[layer_idx]


def get_dspark_aux_layer_ids(vllm_config: VllmConfig) -> tuple[int, ...]:
    """Resolve ordered target capture boundaries without loading a draft model.

    DSpark runners use the upstream checkpoint resolver, including its model-
    specific layer-to-capture-boundary conversion. Target-only P runners use
    explicit connector metadata, which already contains capture boundaries.
    Topology, execution mode and prefix-cache restrictions belong to the
    context backend, not to this shared configuration utility.
    """
    speculative = getattr(vllm_config, "speculative_config", None)
    if speculative is not None and speculative.method == "dspark":
        layer_ids = get_eagle3_aux_layers_from_config(speculative)
    else:
        transfer = getattr(vllm_config, "kv_transfer_config", None)
        extra = getattr(transfer, "kv_connector_extra_config", None) or {}
        layer_ids = extra.get("dspark_aux_hidden_state_layer_ids")
    if layer_ids is None:
        return ()
    num_layers = vllm_config.model_config.hf_text_config.num_hidden_layers
    if (
        not isinstance(layer_ids, (list, tuple))
        or not layer_ids
        or any(
            type(index) is not int or not 0 <= index <= num_layers
            for index in layer_ids
        )
        or list(layer_ids) != sorted(set(layer_ids))
    ):
        raise ValueError(
            "DSpark auxiliary IDs must be ordered unique target-layer boundaries "
            "within the model."
        )
    return tuple(layer_ids)


def as_kv_cache_tensors(cache_or_caches: Any) -> tuple[torch.Tensor, ...]:
    """Normalize one layer's KV cache into a tuple of tensors."""
    if isinstance(cache_or_caches, torch.Tensor):
        return (cache_or_caches,)
    if isinstance(cache_or_caches, (list, tuple)) and all(
        isinstance(cache, torch.Tensor) for cache in cache_or_caches
    ):
        return tuple(cache_or_caches)
    raise TypeError(
        "A layer KV cache must be a tensor or a list/tuple of tensors, but got "
        f"{type(cache_or_caches).__name__}."
    )


def hisparse_indexer_transfer_views(
    caches: Sequence[torch.Tensor], layer: Any
) -> tuple[torch.Tensor, ...]:
    """Recover logical pages from the dense Indexer alias used by attention."""
    stride = getattr(layer, "hisparse_block_stride", 1)
    if stride > 1:
        (dense_cache,) = caches
        return (dense_cache[::stride],)
    return tuple(caches)


@dataclass(frozen=True)
class KVPPConfig:
    """Configuration for KV layer parallelism on Ascend."""

    size: int = 1

    @classmethod
    def from_vllm_config(cls, vllm_config: VllmConfig) -> KVPPConfig:
        additional_config = vllm_config.additional_config or {}
        enabled = TypeAdapter(bool).validate_python(
            additional_config.get("enable_kvpp", False)
        )
        if not enabled:
            return cls()
        parallel_config = vllm_config.parallel_config
        # With DCP disabled, MLA caches are replicated after PCP's KV gather.
        # Share layer ownership over that replica domain, not across DP or PP.
        return cls(
            size=parallel_config.tensor_parallel_size
            * parallel_config.prefill_context_parallel_size
        )


def build_layer_cache_bundles(
    cache_spec: dict[str, KVCacheSpec], draft_layers: set[str] | None = None
) -> dict[str, tuple[str, ...]]:
    draft_layers = draft_layers or set()
    by_index: dict[int, list[str]] = defaultdict(list)
    for name in sorted(
        (name for name in cache_spec if name not in draft_layers),
        key=lambda name: (
            extract_layer_index(name),
            name.endswith(".indexer.k_cache"),
            name,
        ),
    ):
        by_index[extract_layer_index(name)].append(name)
    bundles = {names[0]: tuple(names) for names in by_index.values()}
    # Draft names may reuse target indices or have no numeric index at all.
    bundles.update({name: (name,) for name in sorted(draft_layers)})
    return bundles


def find_draft_layers(
    vllm_config: VllmConfig, local_layer_names: Iterable[str]
) -> set[str]:
    """Read exact worker-local ownership, never infer it from layer indices."""
    spec = vllm_config.speculative_config
    if spec is None or not spec.use_eagle():
        return set()
    context = vllm_config.compilation_config.static_forward_context
    result = set()
    for name in local_layer_names:
        layer = context.get(name)
        if layer is None or not hasattr(layer, "_kvpp_is_draft"):
            raise ValueError(
                f"KVPP draft ownership has not been initialized for {name}."
            )
        if layer._kvpp_is_draft:
            result.add(name)
    return result


def map_kvpp_layers_to_owners(
    vllm_config: VllmConfig, local_layer_names: Iterable[str]
) -> dict[str, int]:
    """Partition PP-local Target KV layers across KVPP ranks.

    ``local_layer_names`` must already be PP-local (typically the keys of the
    current worker's cache spec). Draft layers retain their original TP-local
    allocation and are therefore absent from the returned owner mapping.
    """
    kvpp_size = KVPPConfig.from_vllm_config(vllm_config).size
    # Workers are separate Python processes and may receive layer names from
    # sets or differently ordered dictionaries. Keep both owner insertion
    # order and per-layer cache-bundle order identical on every rank.
    local_layer_names = tuple(local_layer_names)
    draft_layers = find_draft_layers(
        vllm_config,
        local_layer_names,
    )
    layers_by_index: dict[int, list[str]] = defaultdict(list)
    for layer_name in sorted(local_layer_names):
        if layer_name not in draft_layers:
            layers_by_index[extract_layer_index(layer_name)].append(layer_name)

    layer_indices = sorted(layers_by_index)
    base, remainder = divmod(len(layer_indices), kvpp_size)
    layer_owner_ranks: dict[str, int] = {}
    offset = 0
    for owner_rank in range(kvpp_size):
        partition_size = base + int(owner_rank < remainder)
        for layer_index in layer_indices[offset : offset + partition_size]:
            for layer_name in layers_by_index[layer_index]:
                layer_owner_ranks[layer_name] = owner_rank
        offset += partition_size
    return layer_owner_ranks
