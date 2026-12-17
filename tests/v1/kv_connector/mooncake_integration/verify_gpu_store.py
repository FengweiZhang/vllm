# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run once per mode with a fresh CUDA-capable Mooncake Store and one GPU."""

import argparse
import ctypes
import os
from time import monotonic, perf_counter, sleep

import torch

from vllm import LLM, SamplingParams
from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer import get_kv_transfer_group
from vllm.distributed.kv_transfer.kv_connector.v1.gpu_store.pool_keys import (
    block_hash_to_str,
)
from vllm.utils.hashing import get_hash_fn_by_name
from vllm.v1.core.kv_cache_utils import hash_block_tokens


def verify(llm: LLM, direct: bool = False) -> None:
    worker = get_kv_transfer_group().connector_worker
    core = llm.llm_engine.engine_core.engine_core
    pool = core.scheduler.kv_cache_manager.block_pool
    hash_fn = get_hash_fn_by_name(
        core.vllm_config.cache_config.prefix_caching_hash_algo
    )
    params = SamplingParams(temperature=0, max_tokens=8, detokenize=False)
    caches = core.model_executor.driver_worker.worker.model_runner.kv_caches

    def blocks(tokens: list[int], count: int):
        parent = None
        ids, hashes = [], []
        for start in range(0, count, 16):
            parent = hash_block_tokens(hash_fn, parent, tokens[start : start + 16])
            ids.append(pool.get_cached_block(parent, [0])[0].block_id)
            hashes.append(parent)
        return ids, hashes

    def snapshot(tokens: list[int], count: int) -> list[torch.Tensor]:
        ids, _ = blocks(tokens, count)
        return [cache[ids].cpu().view(torch.uint8) for cache in caches]

    def seed_ssd(tokens: list[int]) -> None:
        # Only fixture setup and verification use host copies. A consumer never
        # writes KV, and the local SSD replica must belong to this very Store.
        store = worker.m_store.store
        assert worker.m_store.direct_reader is not None
        count = len(tokens) // 16 * 16
        ids, hashes = blocks(tokens, count)
        db = worker.token_database
        if worker.use_layerwise:
            keys = [
                worker._make_layerwise_full_key(0, block_hash_to_str(h)) for h in hashes
            ]
        else:
            keys = [key for _, _, key, _ in db.process_token_key_strings(count, hashes)]
        assert len(keys) == len(ids)
        cuda = ctypes.CDLL("libcudart.so")
        torch.cuda.synchronize()
        existing = store.batch_probe_local_ssd(keys)
        for block_id, key, present in zip(ids, keys, existing, strict=True):
            if present == 1:
                continue
            ptrs, sizes, _ = db.prepare_value(0, 16, [block_id])
            value = ctypes.create_string_buffer(sum(sizes))
            offset = 0
            for ptr, size in zip(ptrs, sizes, strict=True):
                rc = cuda.cudaMemcpy(
                    ctypes.byref(value, offset),
                    ctypes.c_void_p(ptr),
                    ctypes.c_size_t(size),
                    2,
                )
                if rc:
                    raise RuntimeError(f"cudaMemcpy failed with {rc}")
                offset += size
            if store.put(key, value.raw) != 0:
                raise RuntimeError(f"Failed to seed {key}")
        deadline = monotonic() + 30
        while store.batch_probe_local_ssd(keys) != [1] * len(keys):
            if monotonic() >= deadline:
                raise TimeoutError("Waiting for eligible local SSD replicas")
            sleep(0.1)

    def clear_local() -> None:
        worker.wait_for_previous_save()
        assert llm.reset_prefix_cache()
        for cache in caches:
            cache.zero_()
        torch.cuda.synchronize()

    def generate(prompts):
        return llm.generate(
            [{"prompt_token_ids": tokens} for tokens in prompts], params, use_tqdm=False
        )

    # (prompt length, complete tokens in the pool, expected reused tokens)
    cases = [(137, 128, 128), (128, 128, 127)]
    if direct and worker.use_layerwise:
        cases = [
            (137, 128, 128),
            (128, 128, 112),
            (16, 16, 0),
            (129, 128, 128),
            (128, 112, 112),
        ]
    elif direct:
        cases.append((16, 16, 15))
    for index, (length, available, count) in enumerate(cases):
        start_id = 1000 + (index + 1) * 256
        tokens = list(range(start_id, start_id + length))
        cold = generate([tokens])[0]
        assert cold.num_cached_tokens == 0
        # Include the recomputed block even when this request reuses no KV.
        full_pages = length // 16 * 16
        reference = snapshot(tokens, full_pages)
        if direct:
            seed_ssd(tokens[:available])
        assert reference and all(t.count_nonzero() for t in reference)
        clear_local()
        start = perf_counter()
        warm = generate([tokens])[0]
        torch.cuda.synchronize()
        warm_ms = (perf_counter() - start) * 1000
        assert warm.num_cached_tokens == count, (
            length,
            available,
            count,
            warm.num_cached_tokens,
        )
        assert warm.outputs[0].token_ids == cold.outputs[0].token_ids
        for actual, expected in zip(
            snapshot(tokens, full_pages), reference, strict=True
        ):
            assert torch.equal(actual, expected)
        print(
            f"length={length} available={available} hit={count} "
            f"layers={len(reference)} warm_generate_ms={warm_ms:.3f} "
            f"output={warm.outputs[0].token_ids}"
        )
        clear_local()

    # Two requests with the same hit, different write destinations and tails.
    prefix = list(range(1000, 1064))
    seed = generate([prefix + [29]])[0]
    assert seed.num_cached_tokens == 0
    if direct:
        seed_ssd(prefix)
    clear_local()
    prompts = [prefix + [i] * 81 for i in (27, 28)]
    outputs = generate(prompts)
    assert [o.num_cached_tokens for o in outputs] == [64, 64]
    references = [snapshot(prompt, 144) for prompt in prompts]
    if direct:
        for prompt in prompts:
            seed_ssd(prompt)
    clear_local()
    for prompt, output, expected in zip(prompts, outputs, references, strict=True):
        restored = generate([prompt])[0]
        assert restored.num_cached_tokens == 144, restored.num_cached_tokens
        assert restored.outputs[0].token_ids == output.outputs[0].token_ids
        for actual, original in zip(snapshot(prompt, 144), expected, strict=True):
            assert torch.equal(actual, original)
        clear_local()
    print("Shared prefix and chunked prefill passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--layerwise", action="store_true")
    modes.add_argument("--load-async", action="store_true")
    parser.add_argument("--prefetch-layers", type=int, default=2)
    parser.add_argument("--runtime", help="Use a local tutti-xfer runtime YAML")
    parser.add_argument("--initiator", choices=("cpu", "gpu"), default="gpu")
    args = parser.parse_args()
    extra = {
        "use_layerwise": args.layerwise,
        "load_async": args.load_async,
        "layerwise_prefetch_layers": args.prefetch_layers,
    }
    if args.runtime:
        extra.update(
            backend="mooncake",
            enable_lookup=True,
            load_async=True,
            save_decode_cache=False,
            kv_transfer_mode="tutti_xfer_required",
            tutti_xfer_config_path=args.runtime,
            tutti_xfer_initiator=args.initiator,
        )
    if (
        os.getenv("VLLM_ENABLE_V1_MULTIPROCESSING") != "0"
        or os.getenv("VLLM_BATCH_INVARIANT") != "1"
    ):
        parser.error("Set VLLM_ENABLE_V1_MULTIPROCESSING=0 and VLLM_BATCH_INVARIANT=1")
    llm = LLM(
        model=args.model,
        skip_tokenizer_init=True,
        dtype="bfloat16",
        max_model_len=512,
        max_num_seqs=4,
        max_num_batched_tokens=64,
        block_size=16,
        kv_cache_memory_bytes=128 << 20,
        enforce_eager=True,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        attention_backend="FLASH_ATTN",
        seed=42,
        kv_transfer_config=KVTransferConfig(
            kv_connector="GPUStoreConnector",
            kv_role="kv_consumer" if args.runtime else "kv_both",
            kv_connector_extra_config=extra,
        ),
    )
    try:
        verify(llm, direct=bool(args.runtime))
    finally:
        llm.llm_engine.engine_core.shutdown()


if __name__ == "__main__":
    main()
