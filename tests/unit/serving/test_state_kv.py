import json

from pypto_serving.serving.memory.kv_cache import KvCacheManager
from pypto_serving.config.types import GenerateConfig
from pypto_serving.serving.server.server import ServingServer
from pypto_serving.serving.sched.scheduler import Request, Scheduler, SchedulerConfig


def test_state_kv_capability_and_manifest_are_address_free():
    cache = KvCacheManager(num_blocks=4, block_size=2, enable_prefix_cache=True)
    cache.configure_identity(
        model_id="Qwen3-14B",
        model_revision="revision-a",
        tokenizer_fingerprint="tokenizer-a",
        template_fingerprint="template-a",
    )
    blocks = cache.allocate_blocks(2)
    assert blocks is not None
    hashes = cache.compute_block_hashes([1, 2, 3, 4])
    cache.cache_block(blocks[0], hashes[0])
    cache.cache_block(blocks[1], hashes[1])

    capability = cache.capability()
    assert capability["protocol"] == "boom-kv/1"
    assert capability["cache_namespace"].startswith("pypto-kv-v1/")
    assert capability["runtime_epoch"] == cache.runtime_epoch

    manifest = cache.build_manifest([1, 2, 3, 4], prefix_cache_hit_tokens=4, block_hashes=hashes)
    assert manifest["prefix_cache_hit_tokens"] == 4
    assert len(manifest["blocks"]) == 2
    for block in manifest["blocks"]:
        assert cache.runtime_epoch in block["block_handle"]
        assert ":" not in block["prefix_hash"]


def test_external_plan_requires_current_namespace_and_epoch():
    cache = KvCacheManager(num_blocks=2, block_size=2, enable_prefix_cache=True)
    cache.configure_identity(model_id="Qwen3-14B")
    physical = cache.allocate_blocks(1)
    assert physical is not None
    block_hash = cache.compute_block_hashes([7, 8])[0]
    cache.cache_block(physical[0], block_hash)
    manifest = cache.build_manifest([7, 8], block_hashes=[block_hash])
    plan = {
        "cache_namespace": manifest["cache_namespace"],
        "runtime_epoch": manifest["runtime_epoch"],
        "groups": {"default": manifest["blocks"]},
    }
    assert cache.validate_external_plan(plan)["accepted"] is True
    assert cache.validate_external_plan({**plan, "runtime_epoch": "stale"}) == {
        "accepted": False,
        "reason": "epoch",
        "hit_tokens": 0,
    }


def test_external_prefix_admission_pins_only_contiguous_prompt_blocks():
    cache = KvCacheManager(num_blocks=4, block_size=2, enable_prefix_cache=True)
    cache.configure_identity(model_id="Qwen3-14B")
    physical = cache.allocate_blocks(2)
    assert physical is not None
    prompt = [7, 8, 9, 10, 11]
    hashes = cache.compute_block_hashes(prompt)
    cache.cache_block(physical[0], hashes[0])
    cache.cache_block(physical[1], hashes[1])
    cache.release_blocks_by_ids([block.block_id for block in physical])
    manifest = cache.build_manifest(prompt, block_hashes=hashes)
    plan = {
        "protocol": "boom-kv-plan/2",
        "cache_namespace": manifest["cache_namespace"],
        "runtime_epoch": manifest["runtime_epoch"],
        "groups": {"default": manifest["blocks"]},
    }

    result = cache.acquire_external_prefix(plan, prompt, "request-1")
    assert result["accepted"] is True
    assert result["hit_tokens"] == 4
    assert result["reason"] == "ok"
    assert len(result["block_ids"]) == 2
    assert all(cache.blocks[block_id].ref_cnt == 1 for block_id in result["block_ids"])
    cache.release_blocks_by_ids(result["block_ids"])
    assert all(cache.blocks[block_id].ref_cnt == 0 for block_id in result["block_ids"])

    tampered = {**plan, "groups": {"default": [dict(manifest["blocks"][0], prefix_hash="00")]}}
    rejected = cache.acquire_external_prefix(tampered, prompt, "request-2")
    assert rejected["accepted"] is False
    assert rejected["reason"] == "hash_mismatch"


def test_scheduler_uses_external_prefix_without_second_local_lookup():
    cache = KvCacheManager(num_blocks=4, block_size=2, enable_prefix_cache=True)
    cache.configure_identity(model_id="Qwen3-14B")
    physical = cache.allocate_blocks(2)
    assert physical is not None
    prompt = [7, 8, 9, 10, 11]
    hashes = cache.compute_block_hashes(prompt)
    cache.cache_block(physical[0], hashes[0])
    cache.cache_block(physical[1], hashes[1])
    cache.release_blocks_by_ids([block.block_id for block in physical])
    manifest = cache.build_manifest(prompt, block_hashes=hashes)
    plan = {
        "cache_namespace": manifest["cache_namespace"],
        "runtime_epoch": manifest["runtime_epoch"],
        "groups": {"default": manifest["blocks"]},
    }
    acquired = cache.acquire_external_prefix(plan, prompt, "request-3")
    request = Request(
        request_id="request-3",
        prompt_token_ids=prompt,
        max_new_tokens=2,
        cached_block_ids=list(acquired["block_ids"]),
        block_hashes=hashes,
        num_computed_tokens=acquired["hit_tokens"],
        prefix_cache_hit_tokens=acquired["hit_tokens"],
        external_prefix_plan=True,
    )
    scheduler = Scheduler(SchedulerConfig(max_seq_len=16, max_num_scheduled_tokens=16), cache)
    scheduler.add_request(request)
    output = scheduler.schedule()
    assert output.scheduled_requests
    scheduled = output.scheduled_requests[0]
    assert scheduled.num_computed_tokens == 4
    assert scheduled.num_new_tokens == 1
    assert scheduled.block_ids[:2] == list(acquired["block_ids"])
    scheduler.discard_scheduled_request(scheduled)
    scheduler.abort_request("request-3")


def test_manifest_publishes_external_plan_hit_when_local_counter_is_zero():
    cache = KvCacheManager(num_blocks=2, block_size=2, enable_prefix_cache=True)
    cache.configure_identity(model_id="Qwen3-14B")
    physical = cache.allocate_blocks(1)
    assert physical is not None
    block_hash = cache.compute_block_hashes([7, 8])[0]
    cache.cache_block(physical[0], block_hash)
    manifest = cache.build_manifest(
        [7, 8],
        prefix_cache_hit_tokens=0,
        block_hashes=[block_hash],
        plan_result={"accepted": True, "reason": "ok", "hit_tokens": 2},
    )
    assert manifest["prefix_cache_hit_tokens"] == 2


def test_manifest_external_plan_is_json_serializable():
    cache = KvCacheManager(num_blocks=2, block_size=2, enable_prefix_cache=True)
    cache.configure_identity(model_id="Qwen3-14B")
    physical = cache.allocate_blocks(1)
    assert physical is not None
    block_hash = cache.compute_block_hashes([7, 8])[0]
    cache.cache_block(physical[0], block_hash)
    manifest = cache.build_manifest(
        [7, 8],
        block_hashes=[block_hash],
        plan_result={
            "accepted": True,
            "reason": "ok",
            "hit_tokens": 2,
            "block_ids": [0],
            "block_hashes": [block_hash],
            "all_block_hashes": [block_hash],
        },
    )
    json.dumps(manifest)
    assert "block_hashes" not in manifest["external_plan"]
    assert "all_block_hashes" not in manifest["external_plan"]
    assert "block_ids" not in manifest["external_plan"]


def test_manifest_carries_append_safe_prompt_tokens_and_server_uses_suffix_only():
    cache = KvCacheManager(num_blocks=1, block_size=2, enable_prefix_cache=True)
    cache.configure_identity(model_id="Qwen3-14B")
    manifest = cache.build_manifest(
        [10, 11],
        canonical_prompt="prefix",
    )
    assert manifest["append_safe"] is True
    assert manifest["canonical_prompt"] == "prefix"
    assert manifest["prompt_token_ids"] == [10, 11]

    class _Tokenizer:
        def encode(self, text):
            return [len(text)] if text else []

        def apply_chat_template(self, messages, **kwargs):
            return ""

    class _Engine:
        tokenizer = _Tokenizer()

        async def add_request(self, request_id, prompt, config, **kwargs):
            if False:
                yield None

    server = ServingServer(_Engine(), "Qwen3-14B", GenerateConfig())
    assert server._incremental_prompt_token_ids(
        "prefix+suffix", manifest,
    ) == [10, 11, len("+suffix")]
    assert server._incremental_prompt_token_ids("different", manifest) is None


def test_suffix_message_plan_avoids_rendering_full_history():
    cache = KvCacheManager(num_blocks=1, block_size=2, enable_prefix_cache=True)
    cache.configure_identity(model_id="Qwen3-14B")

    class _Tokenizer:
        def encode(self, text):
            return [len(text)] if text else []

        def apply_chat_template(self, messages, **kwargs):
            return "|".join(message["content"] for message in messages)

    class _Engine:
        tokenizer = _Tokenizer()

    server = ServingServer(_Engine(), "Qwen3-14B", GenerateConfig())
    prompt = "suffix"
    plan = {
        "append_safe": True,
        "context_mode": "suffix_messages",
        "canonical_prompt": "long-history-prefix",
        "prompt_token_ids": [10, 11],
    }
    assert server._incremental_prompt_token_ids(prompt, plan) == [10, 11, len(prompt)]


def test_cache_lifecycle_events_report_eviction_clear_and_snapshot_gap():
    cache = KvCacheManager(num_blocks=1, block_size=2, enable_prefix_cache=True)
    block = cache.allocate_blocks(1)[0]
    block_hash = cache.compute_block_hashes([1, 2])[0]
    cache.cache_block(block, block_hash)
    assert cache.event_batch()["events"] == []
    # Reusing the only page emits an evict event before its hash is replaced.
    cache.release(block)
    replacement = cache.allocate_blocks(1)
    assert replacement is not None
    events = cache.event_batch(since=0)
    assert events["events"][0]["type"] == "evict"
    assert events["events"][0]["prefix_hash"] == block_hash.hex()
    snapshot = cache.cache_snapshot()
    assert snapshot["blocks"] == []
    cleared = cache.clear_prefix_cache()
    assert int(cleared["event_id"]) == events["next_event_id"] + 1
    assert cache.event_batch(since=events["next_event_id"])["events"][0]["type"] == "clear"
