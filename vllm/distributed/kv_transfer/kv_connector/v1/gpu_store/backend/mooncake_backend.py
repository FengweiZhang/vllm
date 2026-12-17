# SPDX-License-Identifier: Apache-2.0
# Standard
import functools
import json
import os
import threading
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, NamedTuple
from weakref import WeakValueDictionary

import regex as re
import torch

# Third Party
from mooncake.store import ReplicateConfig  # type: ignore

from vllm.config import ParallelConfig
from vllm.distributed.kv_transfer.kv_connector.v1.gpu_store.backend import (
    mooncake_layerwise,
)
from vllm.distributed.kv_transfer.kv_connector.v1.gpu_store.backend.base import (
    Backend,
    BatchResultShapeError,
    require_aligned_batch_results,
)
from vllm.distributed.kv_transfer.kv_connector.v1.gpu_store.buffer import (
    BufferDescriptor,
    MemoryLocation,
    buffer_arrays,
)
from vllm.distributed.kv_transfer.kv_connector.v1.gpu_store.cuda_compat import (
    get_global_rank,
    range_debug_enabled,
)
from vllm.distributed.kv_transfer.kv_connector.v1.gpu_store.metadata import (
    get_sharded_mamba_group_ids,
)
from vllm.logger import logger
from vllm.utils.network_utils import get_ip

from ..backend.layerwise_keys import (
    LayerwiseKeyBuilder,
)
from .direct_read import DirectReader, DirectReadError

DEFAULT_GLOBAL_SEGMENT_SIZE = 1073741824  # 1.0 GiB
DEFAULT_LOCAL_BUFFER_SIZE = 1073741824  # 1.0 GiB
DEFAULT_TENANT_ID = "default"
MOONCAKE_LAYERWISE_CLIENT_METHODS = (
    "batch_put_session_start",
    "batch_put_from_multi_buffer_ranges",
    "batch_put_session_end",
    "batch_put_session_revoke",
    "batch_get_session_start",
    "batch_get_into_multi_buffer_ranges",
    "batch_get_session_end",
)
_KVPOOL_RANGE_DEBUG_PREFIX = "[KVPOOL_RANGE_DEBUG]"


class _SharedTransferEngine:
    """Share the worker's Mooncake engine and registrations across Store clients."""

    _lock = threading.Lock()
    _engines: WeakValueDictionary[tuple[str, ...], "_SharedTransferEngine"] = (
        WeakValueDictionary()
    )

    @classmethod
    def acquire(cls, hostname: str, config: "MooncakeStoreConfig"):
        args = (hostname, config.metadata_server, config.protocol, config.device_name)
        with cls._lock:
            shared = cls._engines.get(args)
            if shared is None:
                shared = cls(*args)
                cls._engines[args] = shared
            return shared

    def __init__(self, *args: str):
        from mooncake.engine import TransferEngine

        self.engine = TransferEngine()
        ret = self.engine.initialize(*args)
        if ret != 0:
            raise RuntimeError(f"Mooncake TransferEngine initialization failed: {ret}")
        self._regions: dict[int, tuple[int, int]] = {}

    def register_buffer(self, ptr: int, size: int) -> int:
        with self._lock:
            length, users = self._regions.get(ptr, (size, 0))
            if size != length:
                raise ValueError(f"Conflicting Mooncake region sizes at {ptr:#x}")
            if not users:
                ret = self.engine.register_memory(ptr, size)
                if ret != 0:
                    return ret
            self._regions[ptr] = (length, users + 1)
            return 0

    def unregister_buffer(self, ptr: int) -> int:
        with self._lock:
            length, users = self._regions[ptr]
            if users == 1:
                ret = self.engine.unregister_memory(ptr)
                if ret != 0:
                    return ret
                del self._regions[ptr]
            else:
                self._regions[ptr] = (length, users - 1)
            return 0


def _emit_whole_key_debug_event(direction: str, key_count: int) -> None:
    try:
        if not range_debug_enabled():
            return
        payload = {
            "event": "whole_key",
            "direction": direction,
            "key_count": int(key_count),
        }
        logger.info(
            "%s %s",
            _KVPOOL_RANGE_DEBUG_PREFIX,
            json.dumps(payload, separators=(",", ":")),
        )
    except Exception:
        pass


@functools.lru_cache(maxsize=1)
def _mooncake_setup_supports_ssd_offload() -> bool:
    """True when installed Mooncake exposes SSD kwargs on setup() (v0.3.11+)."""
    from mooncake.store import MooncakeDistributedStore  # type: ignore

    setup = MooncakeDistributedStore.setup
    try:
        import inspect

        sig = inspect.signature(setup)
        return "enable_ssd_offload" in sig.parameters
    except (TypeError, ValueError):
        # pybind11 overloaded bindings often reject inspect.signature
        doc = setup.__doc__ or ""
        return "enable_ssd_offload" in doc


@functools.lru_cache(maxsize=1)
def _mooncake_exist_options_class() -> type | None:
    """Return ``ExistOptions`` when the installed Mooncake exposes it."""
    try:
        from mooncake.store import ExistOptions  # type: ignore

        options = ExistOptions()
        if hasattr(options, "prefetch_to_memory"):
            return ExistOptions
    except Exception:
        pass
    return None


@functools.lru_cache(maxsize=1)
def _mooncake_supports_exist_prefetch() -> bool:
    """True when is_exist / batch_is_exist accept ``ExistOptions`` (RFC #2213,
    kvcache-ai/Mooncake#4272)."""
    return _mooncake_exist_options_class() is not None


@functools.lru_cache(maxsize=1)
def _mooncake_setup_has_config_dict() -> bool:
    """True when ``setup()`` has the config-dict overload that takes the prefetch keys
    (kvcache-ai/Mooncake#4272)."""
    try:
        from mooncake.store import MooncakeDistributedStore  # type: ignore

        doc = MooncakeDistributedStore.setup.__doc__ or ""
    except Exception:
        return False
    if not isinstance(doc, str):
        return False
    return "Supported keys:" in doc and "enable_ssd_prefetch" in doc


def _stringify_setup_cfg(cfg: dict[str, object]) -> dict[str, str]:
    # pybind copies every value through py::str; TryParseBool wants true/false.
    out: dict[str, str] = {}
    for key, val in cfg.items():
        if val is True:
            out[key] = "true"
        elif val is False:
            out[key] = "false"
        else:
            out[key] = str(val)
    return out


class SsdPrefetchConf(NamedTuple):
    """Resolved SSD-prefetch configuration, built once at store setup.

    knobs carries only the throttle keys the user set; the master switch is
    written separately on the config-dict path. use_dict_setup means setup
    must take the config-dict overload, so the store owns its TransferEngine.
    """

    enabled: bool
    options: Any | None
    knobs: dict[str, object]
    use_dict_setup: bool

    @classmethod
    def disabled(cls) -> "SsdPrefetchConf":
        return cls(enabled=False, options=None, knobs={}, use_dict_setup=False)


_SSD_PREFETCH_KNOB_KEYS = ("ssd_prefetch_cooldown_sec", "ssd_prefetch_dedup_ttl_sec")


def _resolve_ssd_prefetch(
    config: "MooncakeStoreConfig", contribute_memory: bool
) -> SsdPrefetchConf:
    """Resolve prefetch for both requesting clients and local SSD holders.

    A requester needs its own prefetch runtime to find and contact remote SSD
    holders, even when it contributes no segment or local SSD storage. Every
    enabled client must use config-dict setup to initialize that runtime.
    """
    # Only local SSD holders receive throttle overrides. Requesting clients
    # without local SSD offload retain Mooncake's per-client defaults.
    knobs: dict[str, object] = {}
    if (
        contribute_memory
        and config.enable_ssd_offload
        and _mooncake_supports_exist_prefetch()
    ):
        for key in _SSD_PREFETCH_KNOB_KEYS:
            value = getattr(config, key, None)
            if value is not None:
                knobs[key] = value

    enabled = bool(getattr(config, "enable_ssd_prefetch", False))
    if enabled and not _mooncake_supports_exist_prefetch():
        logger.warning(
            "enable_ssd_prefetch is true, but the installed Mooncake does not "
            "support ExistOptions on "
            "batch_is_exist / is_exist (kvcache-ai/Mooncake#4272; concept from RFC "
            "#2213). Upgrade Mooncake "
            "to a version that implements this feature. Prefetch will be disabled."
        )
        enabled = False
    elif enabled and not _mooncake_setup_has_config_dict():
        logger.warning(
            "enable_ssd_prefetch is true, but the installed Mooncake setup() has "
            "no config-dict overload "
            "to receive it (kvcache-ai/Mooncake#4272). Prefetch will be disabled."
        )
        enabled = False

    # The keyword overload takes neither the knobs nor the master switch;
    # anything undeliverable is dropped rather than crashing setup().
    use_dict_setup = bool(knobs or enabled) and _mooncake_setup_has_config_dict()
    if knobs and not use_dict_setup:
        logger.warning(
            "SSD prefetch knobs are set, but the installed Mooncake setup() has no "
            "config-dict overload "
            "to receive them (kvcache-ai/Mooncake#4272). The knobs will be ignored."
        )
        knobs = {}

    options = None
    if enabled:
        logger.info("Mooncake SSD prefetch on exist enabled.")
        options_cls = _mooncake_exist_options_class()
        assert options_cls is not None  # guaranteed by the gates above
        options = options_cls()
        options.prefetch_to_memory = True
    return SsdPrefetchConf(
        enabled=enabled, options=options, knobs=knobs, use_dict_setup=use_dict_setup
    )


def _ssd_setup_kwargs(config: "MooncakeStoreConfig") -> dict[str, object]:
    """Keyword args for store.setup(); empty on old Mooncake or when SSD is off."""
    if not config.enable_ssd_offload:
        return {}
    if not _mooncake_setup_supports_ssd_offload():
        raise RuntimeError(
            "mooncake.json has enable_ssd_offload=true, but the installed "
            "Mooncake does not support enable_ssd_offload/ssd_offload_path in "
            "MooncakeDistributedStore.setup(). Upgrade Mooncake to v0.3.11 or "
            "later (see Mooncake ssd-offload.md Step 3A), or set "
            "enable_ssd_offload to false."
        )
    kwargs: dict[str, object] = {
        "enable_ssd_offload": config.enable_ssd_offload,
        "ssd_offload_path": config.ssd_offload_path,
    }
    return kwargs


def _direct_setup_options(
    config: "MooncakeStoreConfig", extra: dict[str, Any]
) -> dict[str, Any]:
    if extra.get("kv_transfer_mode") != "tutti_xfer_required":
        return {}
    if config.enable_ssd_prefetch:
        raise ValueError("tutti-xfer is incompatible with SSD prefetch")
    if not config.enable_ssd_offload:
        raise ValueError(
            "tutti-xfer requires enable_ssd_offload=true in the Store JSON"
        )
    return {
        "enable_ssd_offload": True,
        "ssd_offload_path": config.ssd_offload_path,
        "kv_transfer_mode": extra["kv_transfer_mode"],
        "tutti_xfer_config_path": extra["tutti_xfer_config_path"],
        "tutti_xfer_initiator": extra["tutti_xfer_initiator"],
    }


class MooncakeBackend(Backend):
    layerwise_data_plane: str | None = "block_key"
    LAYERWISE_SEND_FENCE_BACKLOG = 8
    direct_reader: DirectReader | None = None

    @classmethod
    def bind_layerwise_keys(
        cls,
        *,
        vllm_config: Any,
        kv_cache_config: Any,
        model_name: str,
        use_hybrid: bool,
        grouped_block_size: list[int],
    ) -> LayerwiseKeyBuilder:
        parallel = vllm_config.parallel_config
        cache_config = getattr(vllm_config, "cache_config", None)

        def parallel_size(name: str) -> int:
            value = getattr(parallel, name, 1)
            return (
                value if isinstance(value, int) and not isinstance(value, bool) else 1
            )

        pcp_size = parallel_size("prefill_context_parallel_size")
        dcp_size = parallel_size("decode_context_parallel_size")
        stacked_cp = pcp_size > 1 and dcp_size > 1
        if dcp_size > 1 and (getattr(vllm_config, "additional_config", None) or {}).get(
            "enable_kvpp", False
        ):
            raise ValueError(
                "Mooncake layerwise DCP does not support enable_kvpp layer-sharded "
                "caches"
            )
        if dcp_size > 1:
            mooncake_layerwise.validate_dcp_groups(kv_cache_config)
            model_config = getattr(vllm_config, "model_config", None)
            tp_size = parallel.tensor_parallel_size
            if stacked_cp:
                if dcp_size not in (pcp_size, pcp_size * tp_size):
                    raise ValueError(
                        "Stacked DCP must span PCP or PCP x TP; got "
                        f"PCP={pcp_size}, TP={tp_size}, DCP={dcp_size}."
                    )
                if not getattr(model_config, "use_mla", False):
                    raise ValueError(
                        "Mooncake layerwise PCP + DCP requires a model with "
                        "use_mla=True."
                    )
            else:
                num_kv_heads = (
                    1
                    if getattr(model_config, "use_mla", False)
                    else int(
                        getattr(model_config, "get_total_num_kv_heads", lambda: 1)()
                    )
                )
                put_step = tp_size // num_kv_heads if num_kv_heads < tp_size else 1
                if put_step < dcp_size:
                    raise ValueError(
                        "Mooncake layerwise DCP requires put_step >= "
                        "decode_context_parallel_size; got "
                        f"put_step={put_step}, num_kv_heads={num_kv_heads}, "
                        f"tensor_parallel_size={tp_size}, "
                        f"decode_context_parallel_size={dcp_size}."
                    )
            if getattr(cache_config, "prefix_match_unit", None) is not None:
                raise ValueError(
                    "Mooncake layerwise DCP does not support prefix_match_unit."
                )
        mooncake_layerwise.validate_pp_groups(kv_cache_config, parallel)
        if stacked_cp:
            namespace = mooncake_layerwise.stacked_cp_layout_namespace(
                vllm_config, kv_cache_config, grouped_block_size
            )
        else:
            namespace = mooncake_layerwise.layerwise_topology_namespace(
                vllm_config, kv_cache_config
            )
        pp_size = parallel.pipeline_parallel_size
        pcp_sharded_group_ids = get_sharded_mamba_group_ids(kv_cache_config)
        if pp_size > 1:
            logger.info(
                "Mooncake PP namespace=%s rank=%d pp_size=%d config_block_size=%s "
                "group_block_sizes=%s",
                namespace,
                parallel.rank,
                pp_size,
                vllm_config.cache_config.block_size,
                [
                    mooncake_layerwise.group_block_size_signature(g)
                    for g in kv_cache_config.kv_cache_groups
                ]
                if kv_cache_config is not None
                else [],
            )
        if use_hybrid:
            layout = mooncake_layerwise.hybrid_layout_id(
                kv_cache_config, parallel.tensor_parallel_size, namespace=namespace
            )
            block_sizes = tuple(grouped_block_size)

            def make_key(group: int, block_hash: str, head: int, stage: int) -> str:
                return mooncake_layerwise.hybrid_block_key(
                    model_name,
                    layout,
                    group,
                    block_sizes[group],
                    block_hash,
                    head,
                    pp_rank=stage if pp_size > 1 else None,
                )

            return LayerwiseKeyBuilder(
                make_key, pp_size, pcp_size, pcp_sharded_group_ids, dcp_size
            )

        def make_single_group_key(
            group: int, block_hash: str, head: int, stage: int
        ) -> str:
            return mooncake_layerwise.make_block_key(
                model_name, block_hash, head, namespace=namespace, pp_rank=stage
            )

        return LayerwiseKeyBuilder(
            make_single_group_key, pp_size, pcp_size, pcp_sharded_group_ids, dcp_size
        )

    @classmethod
    def send_fence_backlog(cls) -> int:
        return cls.LAYERWISE_SEND_FENCE_BACKLOG

    def __init__(
        self,
        parallel_config: ParallelConfig,
        lazy_init: bool = False,
        contribute_memory: bool = True,
        extra_config: dict[str, Any] | None = None,
    ):
        self.parallel_config = parallel_config
        self.config = MooncakeStoreConfig.load_from_env()
        if self.config.protocol == "ascend":
            raise NotImplementedError(
                f"MooncakeBackend does not support protocol {self.config.protocol!r}."
            )
        self.store: Any | None = None
        # The CUDA runner delegates both registration paths to the connector.
        self._shared_te: _SharedTransferEngine | None = None
        self._device_regions: dict[int, int] = {}
        self._released_regions: set[int] = set()
        self.local_seg: str | None = None
        self._direct_options = (
            _direct_setup_options(self.config, extra_config or {})
            if contribute_memory
            else {}
        )
        self._active_direct_reads = 0
        self._configure_transfer_engine(extra_config)
        self.device_id = torch.cuda.current_device() if contribute_memory else None
        self._lazy_init = lazy_init and self._use_fabric_mem
        self._contribute_memory = contribute_memory
        self._store_initialized = False
        self._store_init_lock = threading.RLock()
        self._prefetch_conf = SsdPrefetchConf.disabled()

        if not self._lazy_init:
            self._initialize_store()

    def _initialize_store(self) -> None:
        self.store = self._setup_store()
        if self._direct_options:
            initiator = self._direct_options["tutti_xfer_initiator"]
            try:
                self.direct_reader = DirectReader(self.store, initiator)
            except Exception:
                self.close()
                raise
        self._store_initialized = True

    def close(self) -> None:
        """Release the store's engine reference after its transfer threads exit."""
        with self._store_init_lock:
            if self.store is not None:
                # If completion is uncertain, only Store.close can drain the
                # retained handles and safely unregister the associated regions.
                if self._shared_te is not None or (
                    self.direct_reader is not None and self.direct_reader.can_unregister
                ):
                    self.unregister_kv_caches()
                result = self.store.close()
                if result not in (None, 0):
                    raise RuntimeError(f"Mooncake store close failed: {result}")
                self.direct_reader = None
                self.store = None
                self._shared_te = None
                self._device_regions.clear()
                self._released_regions.clear()
                self.local_seg = None
                self._store_initialized = False

    def _configure_transfer_engine(self, extra_config: dict[str, Any] | None) -> None:
        if extra_config and extra_config.get("qos_priority") is not None:
            raise ValueError("qos_priority requires the Ascend HIXL transport")
        self._use_fabric_mem = False
        # Direct KV registrations belong to the Store's Runtime, not the shared TE.
        self._use_store_independent_te = bool(self._direct_options)

    def ensure_initialized(self):
        if self._store_initialized:
            return

        with self._store_init_lock:
            if self._store_initialized:
                return

            logger.info(
                "Initializing Mooncake store. metadata_server=%s",
                self.config.metadata_server,
            )
            self._initialize_store()

    def _setup_store(self):
        try:
            from mooncake.store import MooncakeDistributedStore  # type: ignore
        except ImportError as e:
            raise ImportError(
                "Please install mooncake by following the instructions at "
                "https://github.com/kvcache-ai/Mooncake/blob/main/doc/en/build.md "  # noqa: E501
                "to run vLLM with MooncakeConnector."
            ) from e

        self.set_device()
        store = MooncakeDistributedStore()
        local_hostname = get_ip()
        if self._direct_options:
            ssd_kwargs = self._direct_options.copy()
        else:
            self._prefetch_conf = _resolve_ssd_prefetch(
                self.config, self._contribute_memory
            )
            # Scheduler-only clients must not register SSD storage with Mooncake.
            ssd_kwargs = (
                _ssd_setup_kwargs(self.config) if self._contribute_memory else {}
            )
        # Each rank that contributes memory to the pool uses its own SSD
        # directory to avoid bucket file collisions. Key by the globally unique
        # rank so that DP/TP/PP/CP replicas never share a directory (dense and
        # MoE alike); only ranks that contribute memory need an offload dir.
        if ssd_kwargs and ssd_kwargs.get("ssd_offload_path"):
            global_rank = get_global_rank(self.parallel_config)
            rank_path = os.path.join(
                str(ssd_kwargs["ssd_offload_path"]), f"rank_{global_rank}"
            )
            try:
                os.makedirs(rank_path, exist_ok=True)
            except OSError as e:
                raise RuntimeError(
                    "Failed to create per-rank SSD offload directory: "
                    f"{rank_path!r} ({e})"
                ) from e
            ssd_kwargs["ssd_offload_path"] = rank_path
        # The config-dict overload (needed to forward knobs) cannot share the
        # global TransferEngine; the keyword path keeps shared-TE mode.
        if self._prefetch_conf.use_dict_setup:
            ret = self._setup_store_config_dict(store, local_hostname, ssd_kwargs)
        else:
            ret = self._setup_store_kwargs(store, local_hostname, ssd_kwargs)

        if ret != 0:
            msg = "Initialize mooncake failed."
            logger.error(
                "Initialize mooncake failed. ret=%d, metadata_server=%s. Check "
                "mooncake config and network.",
                ret,
                self.config.metadata_server,
            )
            raise RuntimeError(msg)
        if (
            self._shared_te is None
            and self._contribute_memory
            and self.config.preferred_segment
        ):
            get_hostname = getattr(store, "get_hostname", None)
            if get_hostname is not None:
                configured_segment = get_hostname()
                if configured_segment:
                    self.local_seg = configured_segment
                    logger.info(
                        "Mooncake preferred segment for store worker: %s",
                        self.local_seg,
                    )
        if ssd_kwargs:
            logger.info(
                "Mooncake SSD offload enabled (Mode A): path=%s",
                ssd_kwargs["ssd_offload_path"],
            )
        logger.info("Mooncake tenant_id=%s", self.config.tenant_id)
        return store

    def _setup_store_config_dict(
        self,
        store: Any,
        local_hostname: str,
        ssd_kwargs: dict[str, object],
    ) -> int:
        """setup(config) path. The store owns its TransferEngine."""
        self.local_seg = local_hostname
        setup_cfg: dict[str, object] = {
            "local_hostname": local_hostname,
            "metadata_server": self.config.metadata_server,
            "global_segment_size": self.config.global_segment_size
            if self._contribute_memory
            else 0,
            "local_buffer_size": (
                self.config.local_buffer_size if self._contribute_memory else 0
            ),
            "protocol": self.config.protocol,
            "rdma_devices": self.config.device_name or "",
            "master_server_addr": self.config.master_server_address,
        }
        if self.config.tenant_id != DEFAULT_TENANT_ID:
            setup_cfg["tenant_id"] = self.config.tenant_id
        if ssd_kwargs:
            setup_cfg["enable_ssd_offload"] = True
            setup_cfg["ssd_offload_path"] = ssd_kwargs["ssd_offload_path"]
        setup_cfg.update(self._prefetch_conf.knobs)
        if self._prefetch_conf.enabled:
            setup_cfg["enable_ssd_prefetch"] = True
        cfg_str = _stringify_setup_cfg(setup_cfg)
        logger.info(
            "Mooncake store.setup(config) enable_ssd_prefetch=%s",
            cfg_str.get("enable_ssd_prefetch", "false"),
        )
        return store.setup(cfg_str)

    def _setup_store_kwargs(
        self,
        store: Any,
        local_hostname: str,
        ssd_kwargs: dict[str, object],
    ) -> int:
        setup_kwargs = dict(ssd_kwargs)
        setup_kwargs.update(self._prefetch_conf.knobs)
        if self.config.tenant_id != DEFAULT_TENANT_ID:
            setup_kwargs["tenant_id"] = self.config.tenant_id
        # Scheduler clients only query the master and need no GPU engine.
        if not self._contribute_memory:
            self.local_seg = local_hostname
            return store.setup(
                local_hostname=self.local_seg,
                metadata_server=self.config.metadata_server,
                global_segment_size=0,
                local_buffer_size=0,
                protocol="rpc_only",
                rdma_devices="",
                master_server_addr=self.config.master_server_address,
                **setup_kwargs,
            )
        self.local_seg = local_hostname
        if not self._use_store_independent_te:
            self._shared_te = _SharedTransferEngine.acquire(local_hostname, self.config)
            engine = self._shared_te.engine
            self.local_seg = f"{local_hostname}:{engine.get_rpc_port()}"
            setup_kwargs["engine"] = engine.get_engine()
        return store.setup(
            local_hostname=self.local_seg,
            metadata_server=self.config.metadata_server,
            global_segment_size=self.config.global_segment_size,
            local_buffer_size=self.config.local_buffer_size,
            protocol=self.config.protocol,
            rdma_devices=self.config.device_name,
            master_server_addr=self.config.master_server_address,
            **setup_kwargs,
        )

    @classmethod
    def create_scheduler_client(cls, parallel_config: ParallelConfig):
        return cls(parallel_config, contribute_memory=False)

    def set_device(self):
        if self.device_id is not None:
            torch.cuda.set_device(self.device_id)

    @classmethod
    def validate_hisparse_colocated_config(cls) -> None:
        # Closing the client after the SDK reports a timeout cannot protect a
        # pool allocation that the master has already made available for reuse.
        raise ValueError(
            "HiSparse with Mooncake is disabled because a timed-out PUT can "
            "overwrite another pool object "
            "(kvcache-ai/Mooncake#4491). Set backend=memcache and configure the "
            "host_tcp protocol."
        )

    def register_buffer(self, buffers: list[BufferDescriptor]) -> None:
        if any(buffer.memory_location is MemoryLocation.HOST for buffer in buffers):
            raise ValueError("Mooncake does not support Host pool buffers")
        ptrs, sizes = buffer_arrays(buffers)
        with self._store_init_lock:
            try:
                self._register_regions(zip(ptrs, sizes, strict=True))
            except Exception:
                if self.direct_reader is not None:
                    # A partially registered set cannot serve direct KV loads.
                    self.close()
                raise

    def _register_regions(self, regions: Iterable[tuple[int, int]]) -> None:
        assert self.store is not None
        registrar = self._shared_te or self.store
        for ptr, size in regions:
            if ptr in self._device_regions and ptr not in self._released_regions:
                if self._device_regions[ptr] != size:
                    raise ValueError(f"Conflicting Mooncake region sizes at {ptr:#x}")
                continue
            ret = registrar.register_buffer(ptr, size)
            if ret != 0:
                raise RuntimeError(
                    f"Mooncake register_buffer failed for {ptr:#x} with code {ret}"
                )
            self._device_regions[ptr] = size
            self._released_regions.discard(ptr)

    def unregister_kv_caches(self) -> None:
        with self._store_init_lock:
            if self._active_direct_reads or (
                self.direct_reader is not None and not self.direct_reader.can_unregister
            ):
                raise RuntimeError("Cannot unregister KV caches during a direct read")
            for ptr in self._device_regions:
                if ptr in self._released_regions:
                    continue
                assert self.store is not None
                ret = (self._shared_te or self.store).unregister_buffer(ptr)
                if ret != 0:
                    raise RuntimeError(
                        f"Mooncake unregister_buffer failed for {ptr:#x}: {ret}"
                    )
                self._released_regions.add(ptr)

    def restore_kv_caches(self) -> None:
        with self._store_init_lock:
            if self._released_regions:
                self._register_regions(self._device_regions.items())

    def _direct_get(
        self,
        keys: list[str],
        addrs: list[list[int]],
        sizes: list[list[int]],
        src_offsets: list[list[int]] | None = None,
    ) -> list[int]:
        # Protect the gaps between planned batches without blocking owner lookups.
        with self._store_init_lock:
            reader = self.direct_reader
            if reader is None or self._released_regions:
                raise RuntimeError("Direct KV buffers are unavailable")
            self._active_direct_reads += 1
        try:
            return reader.read(keys, addrs, sizes, src_offsets)
        finally:
            with self._store_init_lock:
                self._active_direct_reads -= 1

    def exists(self, keys: list[str]) -> list[int]:
        if self._lazy_init and not self._store_initialized:
            logger.debug(
                "MooncakeBackend.exists called before store initialization; "
                "treating %d keys as missing.",
                len(keys),
            )
            return [0] * len(keys)
        with self._store_init_lock:
            if self.store is None:
                return [0] * len(keys)
            if self.direct_reader is not None:
                return require_aligned_batch_results(
                    "batch_is_exist_local_ssd",
                    keys,
                    self.store.batch_is_exist_local_ssd(keys),
                )
            if self._prefetch_conf.enabled and self._prefetch_conf.options is not None:
                return self.store.batch_is_exist(keys, self._prefetch_conf.options)
            return self.store.batch_is_exist(keys)

    def remove_all(self) -> None:
        """Delete every object on the Mooncake master. The client stays open."""
        if not self._store_initialized or self.store is None:
            return
        removed_count = self.store.remove_all(force=True)
        if removed_count < 0:
            raise RuntimeError(f"Mooncake remove_all failed with code {removed_count}")

    def batch_is_readable(self, keys: list[str]) -> list[bool]:
        """Map committed Mooncake objects to the common readability contract."""
        states = require_aligned_batch_results(
            "batch_is_exist", keys, self.batch_is_exist(keys)
        )
        if any(state not in (0, 1) for state in states):
            raise BatchResultShapeError(
                "batch_is_exist returned states other than 0 or 1"
            )
        return [state == 1 for state in states]

    def _build_replicate_config(self) -> ReplicateConfig:
        config = ReplicateConfig()
        if self.config.preferred_segment:
            config.preferred_segment = self.local_seg
        config.prefer_alloc_in_same_node = self.config.prefer_alloc_in_same_node
        return config

    def validate_layerwise_support(self) -> None:
        """Fail before serving traffic when the installed client is too old."""
        self.ensure_initialized()
        missing_methods = [
            method_name
            for method_name in MOONCAKE_LAYERWISE_CLIENT_METHODS
            if self.store is None
            or not callable(getattr(self.store, method_name, None))
        ]
        if missing_methods:
            raise RuntimeError(
                "Mooncake layerwise requires a client containing the session/range "
                "APIs "
                "from Mooncake PR #2881. Missing methods: " + ", ".join(missing_methods)
            )

    def _call_layerwise_batch(
        self, operation: str, keys: list[str], *args: object
    ) -> list[int]:
        self.ensure_initialized()
        if self.store is None:
            raise RuntimeError(f"Mooncake store is unavailable for {operation}")
        method = getattr(self.store, operation, None)
        if not callable(method):
            raise RuntimeError(f"Mooncake client does not support {operation}")
        return require_aligned_batch_results(operation, keys, method(*args))

    def batch_put_start(self, keys: list[str], sizes: list[int]) -> list[int]:
        return self._call_layerwise_batch(
            "batch_put_session_start",
            keys,
            keys,
            sizes,
            self._build_replicate_config(),
        )

    def batch_copy_put(
        self,
        keys: list[str],
        all_buffers: list[list[int]],
        all_sizes: list[list[int]],
        all_dst_offsets: list[list[int]],
    ) -> list[int]:
        return self._call_layerwise_batch(
            "batch_put_from_multi_buffer_ranges",
            keys,
            keys,
            all_buffers,
            all_sizes,
            all_dst_offsets,
        )

    def batch_commit(self, keys: list[str]) -> list[int]:
        return self._call_layerwise_batch("batch_put_session_end", keys, keys)

    def batch_revoke(self, keys: list[str]) -> list[int]:
        return self._call_layerwise_batch("batch_put_session_revoke", keys, keys)

    def batch_get_start(self, keys: list[str]) -> list[int]:
        return self._call_layerwise_batch("batch_get_session_start", keys, keys)

    def batch_copy_get(
        self,
        keys: list[str],
        all_buffers: list[list[int]],
        all_sizes: list[list[int]],
        all_src_offsets: list[list[int]],
    ) -> list[int]:
        if self.direct_reader is not None:
            return self._direct_get(keys, all_buffers, all_sizes, all_src_offsets)
        return self._call_layerwise_batch(
            "batch_get_into_multi_buffer_ranges",
            keys,
            keys,
            all_buffers,
            all_sizes,
            all_src_offsets,
        )

    def batch_get_end(self, keys: list[str]) -> int:
        self.ensure_initialized()
        if self.store is None:
            raise RuntimeError(
                "Mooncake store is unavailable for batch_get_session_end"
            )
        method = getattr(self.store, "batch_get_session_end", None)
        if not callable(method):
            raise RuntimeError("Mooncake client does not support batch_get_session_end")
        return int(method(keys))

    def put(
        self,
        keys: list[str],
        addrs: list[list[int]],
        sizes: list[list[int]],
        *,
        memory_location: MemoryLocation | None = None,
    ) -> list[bool] | bool:
        if memory_location is MemoryLocation.HOST:
            raise ValueError("Mooncake does not support Host pool transfers")
        self.ensure_initialized()
        assert self.store is not None
        try:
            config = self._build_replicate_config()
            _emit_whole_key_debug_event("put", len(keys))
            res = self.store.batch_put_from_multi_buffers(keys, addrs, sizes, config)
            failed_codes = [int(value) for value in res if value < 0]
            failed_count = len(failed_codes)
            if failed_count:
                error_codes = sorted(set(failed_codes))
                logger.error(
                    "Failed to put %d keys out of %d. error_codes=%s. Check memory "
                    "and store capacity.",
                    failed_count,
                    len(keys),
                    error_codes,
                )
                logger.debug("Failed to put key details. keys=%s, result=%s", keys, res)
                if self._lazy_init:
                    logger.warning(
                        "First DSV4(compress) request failure is expected. This is "
                        "normal behavior."
                    )
            return [int(value) >= 0 for value in res]
        except Exception as e:
            logger.error(
                "Failed to put %d keys out of %d. type=%s, error=%s. Check store "
                "state and memory.",
                len(keys),
                len(keys),
                type(e).__name__,
                e,
            )
            logger.debug("Failed to put key details. keys=%s", keys)
            if self._lazy_init:
                logger.warning(
                    "First DSV4(compress) request failure is expected. This is "
                    "normal behavior."
                )
            return False

    def get(
        self,
        keys: list[str],
        addrs: list[list[int]],
        sizes: list[list[int]],
        *,
        memory_location: MemoryLocation | None = None,
    ):
        if memory_location is MemoryLocation.HOST:
            raise ValueError("Mooncake does not support Host pool transfers")
        if self._lazy_init and not self._store_initialized:
            logger.error(
                "Failed to get %d keys out of %d. Store is not initialized; "
                "call put() first to trigger initialization.",
                len(keys),
                len(keys),
            )
            logger.debug("Failed to get key details. keys=%s", keys)
            return
        assert self.store is not None
        logger.debug(
            "MooncakeBackend.get enter keys=%d sample_keys=%s",
            len(keys),
            keys[:3],
        )
        try:
            _emit_whole_key_debug_event("get", len(keys))
            if self.direct_reader is not None:
                res_list = self._direct_get(keys, addrs, sizes)
            else:
                res = self.store.batch_get_into_multi_buffers(keys, addrs, sizes)
                res_list = list(res)
            failed_codes = [int(value) for value in res_list if value < 0]
            failed_count = len(failed_codes)
            error_codes = sorted(set(failed_codes))
            if failed_count:
                logger.error(
                    "Failed to get %d keys out of %d. error_codes=%s. Check key "
                    "existence and memory state.",
                    failed_count,
                    len(keys),
                    error_codes,
                )
                logger.debug(
                    "Failed to get key details. keys=%s, result=%s", keys, res_list
                )
            for i, value in enumerate(res_list):
                if value > 0:
                    res_list[i] = 0
            return res_list
        except DirectReadError:
            raise
        except Exception as e:
            logger.error(
                "Failed to get %d keys out of %d. type=%s, error=%s. Check store "
                "state and network.",
                len(keys),
                len(keys),
                type(e).__name__,
                e,
            )
            logger.debug("Failed to get key details. keys=%s", keys)
            return None


@dataclass
class MooncakeStoreConfig:
    metadata_server: str
    global_segment_size: int | str
    local_buffer_size: int
    protocol: str
    device_name: str
    master_server_address: str
    preferred_segment: bool
    prefer_alloc_in_same_node: bool
    enable_ssd_offload: bool = False
    ssd_offload_path: str = ""
    tenant_id: str = DEFAULT_TENANT_ID
    enable_ssd_prefetch: bool = False
    # None means "not set in mooncake.json". Omit the knob from setup() so
    # Mooncake keeps its own default (cooldown 5s, dedup 30s).
    ssd_prefetch_cooldown_sec: int | None = None
    ssd_prefetch_dedup_ttl_sec: int | None = None

    def __post_init__(self) -> None:
        if not self.enable_ssd_offload:
            return
        if not self.ssd_offload_path:
            raise ValueError(
                "enable_ssd_offload is true but ssd_offload_path is empty. Set "
                "ssd_offload_path in mooncake.json."
            )
        if not os.path.isabs(self.ssd_offload_path):
            raise ValueError(
                "ssd_offload_path must be an absolute path, got: "
                f"{self.ssd_offload_path!r}"
            )

    @staticmethod
    def from_file(file_path: str) -> "MooncakeStoreConfig":
        with open(file_path) as file:
            config = json.load(file)
        master_server_address = os.getenv("MOONCAKE_MASTER", None)
        global_segment_size_env = os.getenv("MOONCAKE_GLOBAL_SEGMENT_SIZE", None)
        return MooncakeStoreConfig(
            metadata_server=config.get("metadata_server"),
            global_segment_size=_parse_global_segment_size(
                global_segment_size_env
                if global_segment_size_env is not None
                else config.get("global_segment_size", DEFAULT_GLOBAL_SEGMENT_SIZE)
            ),
            local_buffer_size=_parse_global_segment_size(
                config.get("local_buffer_size", DEFAULT_LOCAL_BUFFER_SIZE)
            ),
            protocol=config.get("protocol", "rdma"),
            device_name=config.get("device_name", ""),
            master_server_address=master_server_address
            if master_server_address is not None
            else config.get("master_server_address"),
            preferred_segment=config.get("preferred_segment", False),
            prefer_alloc_in_same_node=config.get("prefer_alloc_in_same_node", True),
            enable_ssd_offload=bool(config.get("enable_ssd_offload", False)),
            ssd_offload_path=config.get("ssd_offload_path", ""),
            tenant_id=_normalize_tenant_id(config.get("tenant_id", DEFAULT_TENANT_ID)),
            enable_ssd_prefetch=bool(config.get("enable_ssd_prefetch", False)),
            ssd_prefetch_cooldown_sec=(
                int(config["ssd_prefetch_cooldown_sec"])
                if config.get("ssd_prefetch_cooldown_sec") is not None
                else None
            ),
            ssd_prefetch_dedup_ttl_sec=(
                int(config["ssd_prefetch_dedup_ttl_sec"])
                if config.get("ssd_prefetch_dedup_ttl_sec") is not None
                else None
            ),
        )

    @staticmethod
    def load_from_env() -> "MooncakeStoreConfig":
        config_path = os.getenv("MOONCAKE_CONFIG_PATH")
        if not config_path:
            raise ValueError(
                "The environment variable 'MOONCAKE_CONFIG_PATH' is not set."
            )
        return MooncakeStoreConfig.from_file(config_path)


def _normalize_tenant_id(value: Any) -> str:
    if value is None:
        return DEFAULT_TENANT_ID
    if not isinstance(value, str):
        raise TypeError(
            f"tenant_id must be a string or null, got {type(value).__name__}: {value!r}"
        )
    tenant_id = value.strip()
    return tenant_id if tenant_id else DEFAULT_TENANT_ID


def _parse_global_segment_size(value) -> int:
    """Parse storage size strings with support for units: GB, MB, KB, B

    Args:
        value: Input value (int, str, or other convertible types)

    Returns:
        int: Size in bytes

    Raises:
        ValueError: For invalid format, missing number, or negative values
        TypeError: For unsupported input types

    """
    if isinstance(value, int):
        return value
    elif not isinstance(value, str):
        try:
            return int(value)
        except (TypeError, ValueError) as e:
            raise TypeError(
                f"Unsupported type for global_segment_size: {type(value)}"
            ) from e

    cleaned_input = value.strip().lower()
    if not cleaned_input:
        raise ValueError("global segment size cannot be empty.")

    UNIT_MULTIPLIERS = {
        "gb": 1024**3,  # 1 GB = 1024^3 bytes
        "mb": 1024**2,  # 1 MB = 1024^2 bytes
        "kb": 1024,  # 1 KB = 1024 bytes
        "b": 1,  # 1 B = 1 byte
    }
    pattern = r"^\s*([\d.]+)\s*(gb|mb|kb|b)?\s*$"
    match = re.match(pattern, cleaned_input)

    if not match:
        raise ValueError(f"Invalid format: '{value}'")

    number_str = match.group(1)
    unit = match.group(2) or "b"

    multiplier = UNIT_MULTIPLIERS[unit]
    return _convert_to_bytes(number_str, multiplier, value)


def _convert_to_bytes(number_str: str, multiplier: int, original_input: str) -> int:
    """Convert numeric string to byte count

    Args:
        number_str: Numeric portion of input
        multiplier: Unit conversion factor
        original_input: Original input string (for error messages)

    Returns:
        int: Byte count

    Raises:
        ValueError: For invalid numbers or negative results

    """
    try:
        numeric_value = float(number_str)
    except ValueError as exc:
        raise ValueError(
            f"Invalid numeric value '{number_str}' in: '{original_input}'"
        ) from exc
    # Calculate byte count
    try:
        byte_count = int(numeric_value * multiplier)
    except OverflowError as exc:
        raise ValueError(f"Storage size too large: '{original_input}'") from exc
    return byte_count
