import base64
import asyncio
import gzip
import hashlib
import json

from pypto_serving.serving.memory.kv_cache import KvCacheManager
from pypto_serving.config.types import GenerateConfig
from pypto_serving.serving.server.server import ServingServer, StateReconcileRequest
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


def test_external_prefix_validation_cache_reuses_manifest_parse_but_rechecks_blocks():
    cache = KvCacheManager(num_blocks=2, block_size=2, enable_prefix_cache=True)
    cache.configure_identity(model_id="Qwen3-14B")
    physical = cache.allocate_blocks(1)
    assert physical is not None
    block_hash = cache.compute_block_hashes([7, 8])[0]
    cache.cache_block(physical[0], block_hash)
    cache.release_blocks_by_ids([physical[0].block_id])
    manifest = cache.build_manifest([7, 8], block_hashes=[block_hash])
    plan = {
        "protocol": "boom-kv-plan/2",
        "cache_namespace": manifest["cache_namespace"],
        "runtime_epoch": manifest["runtime_epoch"],
        "state_id": "state-validation-cache",
        "groups": {"default": manifest["blocks"]},
    }
    first = cache.acquire_external_prefix(plan, [7, 8], "request-first")
    assert first["accepted"] is True
    assert first["validation_cache_hit"] is False
    cache.release_blocks_by_ids(first["block_ids"])

    second = cache.acquire_external_prefix(plan, [7, 8], "request-second")
    assert second["accepted"] is True
    assert second["validation_cache_hit"] is True
    assert second["hit_tokens"] == 2
    cache.release_blocks_by_ids(second["block_ids"])


def test_descriptor_validation_cache_is_shared_across_state_ids():
    cache = KvCacheManager(num_blocks=2, block_size=2, enable_prefix_cache=True)
    cache.configure_identity(model_id="Qwen3-14B")
    physical = cache.allocate_blocks(1)
    assert physical is not None
    block_hash = cache.compute_block_hashes([7, 8])[0]
    cache.cache_block(physical[0], block_hash)
    cache.release_blocks_by_ids([physical[0].block_id])
    manifest = cache.build_manifest([7, 8], block_hashes=[block_hash])

    def plan(state_id):
        return {
            "protocol": "boom-kv-plan/2",
            "cache_namespace": manifest["cache_namespace"],
            "runtime_epoch": manifest["runtime_epoch"],
            "state_id": state_id,
            "groups": {"default": manifest["blocks"]},
        }

    first = cache.acquire_external_prefix(plan("state-a"), [7, 8], "request-a")
    assert first["descriptor_cache_hit"] is False
    cache.release_blocks_by_ids(first["block_ids"])
    second = cache.acquire_external_prefix(plan("state-b"), [7, 8], "request-b")
    assert second["validation_cache_hit"] is False
    assert second["descriptor_cache_hit"] is True
    cache.release_blocks_by_ids(second["block_ids"])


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


def test_external_suffix_plan_reuses_manifest_hashes_and_hashes_only_tail():
    cache = KvCacheManager(num_blocks=3, block_size=2, enable_prefix_cache=True)
    cache.configure_identity(model_id="Qwen3-14B")
    previous_prompt = [7, 8, 9, 10]
    current_prompt = previous_prompt + [11, 12]
    physical = cache.allocate_blocks(2)
    assert physical is not None
    full_hashes = cache.compute_block_hashes(current_prompt)
    cache.cache_block(physical[0], full_hashes[0])
    cache.cache_block(physical[1], full_hashes[1])
    cache.release_blocks_by_ids([block.block_id for block in physical])

    manifest = cache.build_manifest(
        previous_prompt,
        block_hashes=cache.compute_block_hashes(previous_prompt),
        canonical_prompt="previous",
    )
    plan = {
        "protocol": "boom-kv-plan/2",
        "cache_namespace": manifest["cache_namespace"],
        "runtime_epoch": manifest["runtime_epoch"],
        "context_mode": "suffix_messages",
        "prompt_token_ids": previous_prompt,
        "groups": {"default": manifest["blocks"]},
    }

    original_compute = cache.compute_block_hashes

    def fail_on_full_rehash(_token_ids):
        raise AssertionError("external suffix admission must not rehash the stable prefix")

    cache.compute_block_hashes = fail_on_full_rehash
    try:
        result = cache.acquire_external_prefix(plan, current_prompt, "request-fast")
    finally:
        cache.compute_block_hashes = original_compute

    assert result["accepted"] is True
    assert result["hit_tokens"] == 4
    assert result["all_block_hashes"] == full_hashes
    cache.release_blocks_by_ids(result["block_ids"])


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


def test_manifest_keeps_state_owned_prefix_after_request_index_clear():
    """A resumed state must publish its old pages into the next manifest.

    ``clear_request_prefix_cache`` models the request-level miss used by the
    StateKV benchmark.  It removes ``hash_to_block`` entries but intentionally
    leaves state-owned pages resident.  Manifest construction therefore has
    to use the admission proof/id pair for the stable prefix and the normal
    index for newly allocated suffix pages.
    """
    cache = KvCacheManager(num_blocks=3, block_size=2, enable_state_kv=True)
    cache.configure_identity(model_id="Qwen3-14B")
    physical = cache.allocate_blocks(2)
    assert physical is not None
    # The serving cache intentionally retains only complete prompt pages.  A
    # three-token source therefore owns one two-token page, while the
    # five-token continuation has one newly completed suffix page.
    previous_prompt = [1, 2, 3]
    current_prompt = previous_prompt + [4, 5]
    previous_hashes = cache.compute_block_hashes(previous_prompt)
    current_hashes = cache.compute_block_hashes(current_prompt)
    cache.cache_block(physical[0], previous_hashes[0])

    cache.open_state("state-source")
    cache.publish_state(
        "state-source",
        [physical[0].block_id],
        logical_length=2,
        token_ids=previous_prompt,
        block_hashes=previous_hashes,
    )
    cache.release_blocks_by_ids([physical[0].block_id])
    cache.clear_request_prefix_cache()

    resumed = cache.attach_state_request(
        "state-source",
        "request-continuation",
        block_hashes=previous_hashes,
    )
    assert resumed["accepted"] is True
    cache.cache_block(physical[1], current_hashes[1])

    manifest = cache.build_manifest(
        current_prompt,
        block_hashes=current_hashes,
        plan_result={**resumed, "all_block_hashes": current_hashes},
    )
    assert [block["block_index"] for block in manifest["blocks"]] == [0, 1]
    assert [block["prefix_hash"] for block in manifest["blocks"]] == [
        value.hex() for value in current_hashes
    ]
    cache.detach_state_request("request-continuation")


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

    cache.configure_identity(
        model_id="Qwen3-14B",
        model_revision="PyptoQwen14BExecutor",
        tokenizer_fingerprint="tokenizer-v1",
        template_fingerprint="template-v1",
    )
    with_output = cache.build_manifest(
        [10, 11], output_token_ids=[12, 13], output_finish_reason="FINISHED_LENGTH"
    )
    assert with_output["output_token_ids"] == [12, 13]
    assert with_output["output_token_count"] == 2
    assert len(with_output["output_token_digest"]) == 64
    assert with_output["output_token_proof"] == "exact"
    assert with_output["output_finish_reason"] == "FINISHED_LENGTH"
    assert with_output["tokenizer_fingerprint"] == "tokenizer-v1"
    assert with_output["template_fingerprint"] == "template-v1"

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


def test_manifest_keeps_exact_proof_for_zero_token_terminal_output():
    cache = KvCacheManager(num_blocks=1, block_size=2, enable_prefix_cache=True)
    cache.configure_identity(model_id="Qwen3-14B")

    legacy = cache.build_manifest([10, 11])
    assert "output_token_proof" not in legacy

    terminal = cache.build_manifest(
        [10, 11], output_token_ids=[], output_finish_reason="FINISHED_EOS"
    )
    assert terminal["output_token_ids"] == []
    assert terminal["output_token_count"] == 0
    assert terminal["output_token_digest"] == hashlib.sha256(b"[]").hexdigest()
    assert terminal["output_token_proof"] == "exact"
    assert terminal["output_finish_reason"] == "FINISHED_EOS"


def test_output_token_manifest_requires_exact_suffix_proof():
    class _Tokenizer:
        def encode(self, text):
            return [7, 8, 9, 10] if text == "suffix" else []

    class _Engine:
        tokenizer = _Tokenizer()

    server = ServingServer(_Engine(), "Qwen3-14B", GenerateConfig())
    output_ids = [7, 8]
    manifest = {
        "append_safe": True,
        "context_mode": "suffix_messages",
        "canonical_prompt": "ignored",
        "prompt_token_ids": [1, 2],
        "output_token_ids": output_ids,
        "output_token_count": len(output_ids),
        "output_token_digest": hashlib.sha256(
            json.dumps(output_ids, separators=(",", ":")).encode()
        ).hexdigest(),
    }
    assert server._incremental_prompt_token_ids("suffix", manifest) == [1, 2, 7, 8, 9, 10]
    assert manifest["_output_token_proof"] == "matched"

    mismatch = dict(manifest)
    mismatch["output_token_ids"] = [8, 7]
    assert server._incremental_prompt_token_ids("suffix", mismatch) is None
    assert mismatch["_output_token_proof"] == "digest_mismatch"


def test_output_token_manifest_requires_count_and_identity_proof():
    class _Tokenizer:
        name_or_path = "tokenizer-v1"
        chat_template = "template-v1"

        def encode(self, text):
            return [7, 8, 9]

    class _Engine:
        tokenizer = _Tokenizer()

        def kv_capability(self):
            return {
                "tokenizer_fingerprint": "tokenizer-v1",
                "template_fingerprint": "template-v1",
            }

    server = ServingServer(_Engine(), "Qwen3-14B", GenerateConfig())
    output_ids = [7, 8]
    digest = hashlib.sha256(
        json.dumps(output_ids, separators=(",", ":")).encode()
    ).hexdigest()
    base = {
        "append_safe": True,
        "context_mode": "suffix_messages",
        "canonical_prompt": "ignored",
        "prompt_token_ids": [1, 2],
        "output_token_ids": output_ids,
        "output_token_count": len(output_ids),
        "output_token_digest": digest,
        "tokenizer_fingerprint": "tokenizer-v1",
        "template_fingerprint": "template-v1",
    }
    assert server._incremental_prompt_token_ids("suffix", base) == [1, 2, 7, 8, 9]
    assert base["_output_token_proof"] == "matched"

    missing_count = dict(base)
    missing_count.pop("output_token_count")
    assert server._incremental_prompt_token_ids("suffix", missing_count) is None
    assert missing_count["_output_token_proof"] == "missing_output_count"

    wrong_identity = dict(base)
    wrong_identity["tokenizer_fingerprint"] = "tokenizer-v2"
    assert server._incremental_prompt_token_ids("suffix", wrong_identity) is None
    assert wrong_identity["_output_token_proof"] == "identity_mismatch"


def test_output_token_proof_allows_qwen_assistant_marker_prefix():
    class _Tokenizer:
        def encode(self, text):
            return [101, 102, 7, 8, 9] if text == "suffix" else []

    class _Engine:
        tokenizer = _Tokenizer()

    output_ids = [7, 8]
    manifest = {
        "append_safe": True,
        "context_mode": "suffix_messages",
        "canonical_prompt": "ignored",
        "prompt_token_ids": [1, 2],
        "output_token_ids": output_ids,
        "output_token_count": len(output_ids),
        "output_token_digest": hashlib.sha256(
            json.dumps(output_ids, separators=(",", ":")).encode()
        ).hexdigest(),
        "output_token_proof": "exact",
    }
    server = ServingServer(_Engine(), "Qwen3-14B", GenerateConfig())

    assert server._incremental_prompt_token_ids("suffix", manifest) == [
        1, 2, 101, 102, 7, 8, 9
    ]
    assert manifest["_output_token_proof"] == "matched"
    assert manifest["_output_token_proof_offset"] == 2
    assert manifest["_prompt_token_manifest_verified"] is True


def test_output_token_suffix_mismatch_keeps_prompt_prefix_reuse():
    class _Tokenizer:
        def encode(self, text):
            return [9, 10, 11] if text == "suffix" else []

    class _Engine:
        tokenizer = _Tokenizer()

    output_ids = [7, 8]
    manifest = {
        "append_safe": True,
        "context_mode": "suffix_messages",
        "canonical_prompt": "ignored",
        "prompt_token_ids": [1, 2],
        "output_token_ids": output_ids,
        "output_token_count": len(output_ids),
        "output_token_digest": hashlib.sha256(
            json.dumps(output_ids, separators=(",", ":")).encode()
        ).hexdigest(),
        "output_token_proof": "exact",
    }
    server = ServingServer(_Engine(), "Qwen3-14B", GenerateConfig())

    assert server._incremental_prompt_token_ids("suffix", manifest) == [1, 2, 9, 10, 11]
    assert manifest["_output_token_proof"] == "suffix_token_mismatch"
    assert manifest["_prompt_token_manifest_verified"] is True


def test_zero_token_output_proof_allows_prompt_manifest_reuse():
    class _Tokenizer:
        def encode(self, text):
            return [7, 8, 9]

    class _Engine:
        tokenizer = _Tokenizer()

    manifest = {
        "append_safe": True,
        "context_mode": "suffix_messages",
        "canonical_prompt": "ignored",
        "prompt_token_ids": [1, 2],
        "output_token_ids": [],
        "output_token_count": 0,
        "output_token_digest": hashlib.sha256(b"[]").hexdigest(),
        "output_token_proof": "exact",
    }
    server = ServingServer(_Engine(), "Qwen3-14B", GenerateConfig())

    assert server._incremental_prompt_token_ids("suffix", manifest) == [1, 2, 7, 8, 9]
    assert manifest["_output_token_proof"] == "matched"
    assert manifest["_prompt_token_manifest_verified"] is True


def test_server_decodes_compressed_prompt_manifest():
    class _Tokenizer:
        def encode(self, text):
            return [len(text)] if text else []

    class _Engine:
        tokenizer = _Tokenizer()

    prefix_ids = list(range(128))
    encoded = base64.b64encode(gzip.compress(json.dumps(prefix_ids).encode())).decode()
    plan = {
        "append_safe": True,
        "context_mode": "suffix_messages",
        "canonical_prompt": "ignored for suffix_messages",
        "prompt_token_ids_encoding": "gzip+base64-json",
        "prompt_token_ids_gzip_base64": encoded,
    }
    server = ServingServer(_Engine(), "Qwen3-14B", GenerateConfig())
    assert server._incremental_prompt_token_ids("suffix", plan) == prefix_ids + [6]
    assert plan["prompt_token_ids"] == prefix_ids

    # A retry carrying the same compressed manifest reuses the decoded vector
    # instead of repeating base64/gzip/JSON work.
    retry_plan = {
        "append_safe": True,
        "context_mode": "suffix_messages",
        "canonical_prompt": "ignored for suffix_messages",
        "prompt_token_ids_encoding": "gzip+base64-json",
        "prompt_token_ids_gzip_base64": encoded,
    }
    assert server._incremental_prompt_token_ids("suffix", retry_plan) == prefix_ids + [6]
    assert retry_plan["_manifest_decode_cache_hit"] is True


def test_server_reuses_prompt_ids_by_digest_without_payload():
    class _Tokenizer:
        def encode(self, text):
            return [len(text)] if text else []

    class _Engine:
        tokenizer = _Tokenizer()

    server = ServingServer(_Engine(), "Qwen3-14B", GenerateConfig())
    prefix_ids = [4, 5, 6]
    server._remember_token_manifest(prefix_ids)
    digest = hashlib.sha256(json.dumps(prefix_ids, separators=(",", ":")).encode()).hexdigest()
    plan = {
        "append_safe": True,
        "context_mode": "suffix_messages",
        "canonical_prompt": "ignored",
        "prompt_token_digest": digest,
    }
    assert server._incremental_prompt_token_ids("suffix", plan) == prefix_ids + [6]
    assert plan["_token_digest_cache_hit"] is True


def test_suffix_token_ids_trim_chat_template_boundary_overlap():
    class _Tokenizer:
        def encode(self, text):
            assert text == "suffix"
            # The first three suffix tokens repeat the generation marker at
            # the end of the persisted prompt.  They must occur once after
            # concatenation, not twice.
            return [7, 8, 9, 10, 11]

    class _Engine:
        tokenizer = _Tokenizer()

    server = ServingServer(_Engine(), "Qwen3-14B", GenerateConfig())
    plan = {
        "append_safe": True,
        "context_mode": "suffix_messages",
        "canonical_prompt": "ignored for suffix_messages",
        "prompt_token_ids": [1, 2, 7, 8, 9],
    }
    assert server._incremental_prompt_token_ids("suffix", plan) == [1, 2, 7, 8, 9, 10, 11]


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


def test_state_kv_timing_protocol_is_bounded_and_address_free():
    cache = KvCacheManager(num_blocks=1, block_size=2, enable_state_kv=True)
    cache.record_timing(
        "state_admission",
        1.25,
        request_id="request-a",
        state_id="state-a",
        accepted=True,
        hit_tokens=128,
        local_block=object(),  # non-JSON diagnostic metadata is dropped
    )
    batch = cache.timing_batch()
    assert batch["protocol"] == "boom-kv-timings/1"
    assert batch["timings"] == [{
        "timing_id": "1",
        "phase": "state_admission",
        "duration_ms": 1.25,
        "request_id": "request-a",
        "state_id": "state-a",
        "accepted": True,
        "hit_tokens": 128,
    }]
    assert "local_block" not in batch["timings"][0]


def test_server_exposes_state_kv_timing_endpoint_handler():
    class _Engine:
        def kv_timings(self, *, since, limit):
            assert (since, limit) == (4, 7)
            return {"protocol": "boom-kv-timings/1", "timings": []}

    server = ServingServer(_Engine(), "Qwen3-14B", GenerateConfig())
    response = asyncio.run(server._kv_timings(since=4, limit=7))
    assert json.loads(response.body) == {
        "protocol": "boom-kv-timings/1",
        "timings": [],
    }


def test_server_exposes_state_reconcile_endpoint_handler():
    class _Engine:
        def state_reconcile(self, snapshot):
            assert snapshot == {"agent": {"generation": 3}}
            return {"changed_state_ids": ["agent"], "count": 1}

    server = ServingServer(_Engine(), "Qwen3-14B", GenerateConfig())
    response = asyncio.run(
        server._state_reconcile(
            StateReconcileRequest(snapshot={"agent": {"generation": 3}})
        )
    )
    assert json.loads(response.body) == {"changed_state_ids": ["agent"], "count": 1}


def test_server_state_release_returns_conflict_for_active_request():
    class _Engine:
        def state_release(self, state_id):
            assert state_id == "agent-active"
            raise ValueError("state_has_active_requests")

    server = ServingServer(_Engine(), "Qwen3-14B", GenerateConfig())
    response = asyncio.run(server._state_release("agent-active"))
    assert response.status_code == 409
    assert json.loads(response.body) == {
        "status": "error",
        "reason": "state_has_active_requests",
    }
