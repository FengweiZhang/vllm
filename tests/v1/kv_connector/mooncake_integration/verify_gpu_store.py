# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run once per mode with a fresh CUDA-capable Mooncake Store and one GPU."""

import argparse
import os
from time import perf_counter

import torch

from vllm import LLM, SamplingParams
from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer import get_kv_transfer_group
from vllm.utils.hashing import get_hash_fn_by_name
from vllm.v1.core.kv_cache_utils import hash_block_tokens


def verify(llm: LLM) -> None:
    worker = get_kv_transfer_group().connector_worker
    core = llm.llm_engine.engine_core.engine_core
    pool = core.scheduler.kv_cache_manager.block_pool
    hash_fn = get_hash_fn_by_name(
        core.vllm_config.cache_config.prefix_caching_hash_algo
    )
    params = SamplingParams(temperature=0, max_tokens=8, detokenize=False)
    caches = core.model_executor.driver_worker.worker.model_runner.kv_caches

    def snapshot(tokens: list[int], count: int) -> list[torch.Tensor]:
        parent = None
        ids = []
        for start in range(0, count, 16):
            parent = hash_block_tokens(hash_fn, parent, tokens[start : start + 16])
            ids.append(pool.get_cached_block(parent, [0])[0].block_id)
        return [cache[ids].cpu().view(torch.uint8) for cache in caches]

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

    for length in (137, 128):
        tokens = list(range(1000 + length * 16, 1000 + length * 16 + length))
        count = min(length - 1, length // 16 * 16)
        cold = generate([tokens])[0]
        assert cold.num_cached_tokens == 0
        reference = snapshot(tokens, count)
        assert reference and all(t.count_nonzero() for t in reference)
        clear_local()
        start = perf_counter()
        warm = generate([tokens])[0]
        torch.cuda.synchronize()
        warm_ms = (perf_counter() - start) * 1000
        assert warm.num_cached_tokens == count, warm.num_cached_tokens
        assert warm.outputs[0].token_ids == cold.outputs[0].token_ids
        for actual, expected in zip(snapshot(tokens, count), reference, strict=True):
            assert torch.equal(actual, expected)
        print(
            f"length={length} hit={count} layers={len(reference)} "
            f"warm_generate_ms={warm_ms:.3f} output={warm.outputs[0].token_ids}"
        )
        clear_local()

    # Two requests with the same hit, different write destinations and tails.
    prefix = list(range(1000, 1064))
    seed = generate([prefix + [29]])[0]
    assert seed.num_cached_tokens == 0
    clear_local()
    prompts = [prefix + [i] * 81 for i in (27, 28)]
    outputs = generate(prompts)
    assert [o.num_cached_tokens for o in outputs] == [64, 64]
    clear_local()
    for prompt, output in zip(prompts, outputs, strict=True):
        restored = generate([prompt])[0]
        assert restored.num_cached_tokens == 144, restored.num_cached_tokens
        assert restored.outputs[0].token_ids == output.outputs[0].token_ids
        clear_local()
    print("Shared prefix and chunked prefill passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--layerwise", action="store_true")
    modes.add_argument("--load-async", action="store_true")
    parser.add_argument("--prefetch-layers", type=int, default=2)
    args = parser.parse_args()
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
            kv_role="kv_both",
            kv_connector_extra_config={
                "use_layerwise": args.layerwise,
                "load_async": args.load_async,
                "layerwise_prefetch_layers": args.prefetch_layers,
            },
        ),
    )
    try:
        verify(llm)
    finally:
        llm.llm_engine.engine_core.shutdown()


if __name__ == "__main__":
    main()
