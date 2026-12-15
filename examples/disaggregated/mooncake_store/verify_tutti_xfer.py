# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Verify full-block SSD restore with a single Qwen2.5-0.5B consumer.

Use a fresh offload-enabled master and embedded Store. See
features/mooncake_store_connector_usage.md for the runtime settings.
"""

import argparse
import ctypes
import os
import time

import torch

from vllm import LLM, SamplingParams
from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer import get_kv_transfer_group
from vllm.utils.hashing import get_hash_fn_by_name
from vllm.v1.core.kv_cache_utils import hash_block_tokens


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--runtime", required=True)
    parser.add_argument("--initiator", choices=["cpu", "gpu"], required=True)
    args = parser.parse_args()
    if os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") != "0":
        parser.error("Set VLLM_ENABLE_V1_MULTIPROCESSING=0 for in-process KV access")
    config = KVTransferConfig(
        kv_connector="MooncakeStoreConnector",
        kv_role="kv_consumer",
        kv_connector_extra_config={
            "kv_transfer_mode": "tutti_xfer_required",
            "tutti_xfer_initiator": args.initiator,
            "tutti_xfer_config_path": args.runtime,
        },
    )
    llm = LLM(
        model=args.model,
        skip_tokenizer_init=True,
        dtype="bfloat16",
        block_size=16,
        max_model_len=512,
        max_num_seqs=4,
        kv_cache_memory_bytes=384 << 20,
        enforce_eager=True,
        enable_prefix_caching=True,
        kv_transfer_config=config,
        attention_backend="FLASH_ATTN",
        seed=42,
    )
    try:
        verify(llm)
    finally:
        llm.llm_engine.engine_core.shutdown()


def verify(llm: LLM):
    worker = get_kv_transfer_group().connector_worker
    layout = worker.token_dbs[0].store_layout
    core = llm.llm_engine.engine_core.engine_core
    pool = core.scheduler.kv_cache_manager.block_pool
    hash_fn = get_hash_fn_by_name(worker.cache_config.prefix_caching_hash_algo)
    tokens = list(range(1000, 1137))
    params = SamplingParams(temperature=0, max_tokens=8, detokenize=False)
    chunks = [(i, i + 16) for i in range(0, 128, 16)]
    hashes = []
    parent = None
    for start, end in chunks:
        parent = hash_block_tokens(hash_fn, parent, tokens[start:end])
        hashes.append(parent)
    keys = [layout.key_for(0, h) for h in hashes]

    def generate():
        return llm.generate([{"prompt_token_ids": tokens}], params, use_tqdm=False)[0]

    # Read the exact layout used by the connector, including any layer padding.
    # Host copies are confined to fixture preparation and post-load verification.
    cuda = ctypes.CDLL("libcudart.so")

    def snapshot():
        torch.cuda.synchronize()
        ids = [pool.get_cached_block(h, [0])[0].block_id for h in hashes]
        addrs, sizes, _ = layout.prepare_values(chunks, ids, [0] * len(ids))
        values = []
        for row, lengths in zip(addrs, sizes, strict=True):
            value = ctypes.create_string_buffer(sum(lengths))
            offset = 0
            for addr, size in zip(row, lengths, strict=True):
                rc = cuda.cudaMemcpy(
                    ctypes.byref(value, offset),
                    ctypes.c_void_p(addr),
                    ctypes.c_size_t(size),
                    2,
                )
                if rc:
                    raise RuntimeError(f"cudaMemcpy failed with {rc}")
                offset += size
            values.append(value.raw)
        return values

    reference = generate()
    assert reference.num_cached_tokens == 0
    values = snapshot()
    for key, value in zip(keys, values, strict=True):
        if worker.store.put(key, value) != 0:
            raise RuntimeError(f"Failed to seed {key}")
    deadline = time.monotonic() + 30
    while worker.store.batch_probe_local_ssd(keys) != [1] * len(keys):
        if time.monotonic() >= deadline:
            raise TimeoutError("Waiting for eligible local SSD replicas")
        time.sleep(0.1)

    if not llm.reset_prefix_cache():
        raise RuntimeError("Local prefix cache is still in use")
    for addr, size in worker._device_regions.items():
        if cuda.cudaMemset(ctypes.c_void_p(addr), 0, ctypes.c_size_t(size)):
            raise RuntimeError("Failed to clear KV storage")
    torch.cuda.synchronize()
    restored = generate()
    assert restored.num_cached_tokens == 128
    assert snapshot() == values
    assert restored.outputs[0].token_ids == reference.outputs[0].token_ids
    print(
        f"Restored {len(keys)} blocks, {sum(map(len, values))} bytes, "
        f"{restored.num_cached_tokens} cached tokens, "
        f"output {restored.outputs[0].token_ids}"
    )


if __name__ == "__main__":
    main()
