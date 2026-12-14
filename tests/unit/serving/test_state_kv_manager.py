import pytest

from pypto_serving.serving.memory.kv_cache import KvCacheManager
from pypto_serving.config.types import KVCacheGroupSpec, KVCacheSpec
from pypto_serving.serving.memory.state_kv import StateKVError
from pypto_serving.serving.sched.scheduler import Request, RequestStatus, Scheduler, SchedulerConfig


def _resident_cache(*, blocks=2, block_size=2):
    cache = KvCacheManager(
        num_blocks=blocks,
        block_size=block_size,
        enable_prefix_cache=True,
        enable_state_kv=True,
    )
    physical = cache.allocate_blocks(blocks)
    assert physical is not None
    hashes = cache.compute_block_hashes(list(range(blocks * block_size)))
    for block, block_hash in zip(physical, hashes):
        cache.cache_block(block, block_hash)
    return cache, physical


def test_state_hash_chain_reuses_verified_prefix_and_hashes_only_suffix():
    cache = KvCacheManager(num_blocks=4, block_size=2, enable_prefix_cache=True, enable_state_kv=True)
    tokens = list(range(8))
    full = cache.compute_block_hashes(tokens)

    assert cache.extend_block_hashes(tokens, full[:2]) == full
    assert cache.extend_block_hashes(tokens, full) == full
    with pytest.raises(ValueError, match="exceeds prompt token length"):
        cache.extend_block_hashes(tokens[:3], full[:2])


def test_state_owner_survives_request_release_and_resume():
    cache, physical = _resident_cache()
    state = cache.open_state("agent-1", state_epoch=4)
    assert state["status"] == "open"

    published = cache.publish_state(
        "agent-1",
        [block.block_id for block in physical],
        logical_length=4,
        token_ids=[0, 1, 2, 3],
        state_epoch=4,
    )
    assert published["generation"] == 1
    assert published["status"] == "resident"
    assert all(block.state_ref_cnt == 1 for block in physical)

    # The request that produced the state can release its refs while the
    # state owner keeps both pages out of the allocator free queue.
    cache.release_blocks_by_ids([block.block_id for block in physical])
    assert all(block.ref_cnt == 1 for block in physical)

    resumed = cache.attach_state_request("agent-1", "request-2", state_epoch=4, generation=1)
    assert resumed["accepted"] is True
    assert resumed["hit_tokens"] == 4
    cache.detach_state_request("request-2", resumed["block_ids"])
    assert all(block.ref_cnt == 1 for block in physical)

    evicted = cache.evict_state("agent-1", reason="pressure")
    assert evicted["status"] == "evicted"
    assert all(block.ref_cnt == 0 and block.state_ref_cnt == 0 for block in physical)


def test_request_cache_clear_preserves_state_owner_for_cache_miss_replay():
    """The cache-miss experiment must not evict the state-owned physical page."""
    cache, physical = _resident_cache(blocks=1)
    tokens = [0, 1]
    hashes = cache.compute_block_hashes(tokens)
    cache.open_state("agent-cache-miss")
    cache.publish_state(
        "agent-cache-miss",
        [physical[0].block_id],
        logical_length=len(tokens),
        token_ids=tokens,
        block_hashes=hashes,
    )
    cache.release_blocks_by_ids([physical[0].block_id])
    assert physical[0].state_ref_cnt == 1
    assert physical[0].block_hash == hashes[0]

    cleared = cache.clear_request_prefix_cache()
    assert cleared["protocol"] == "boom-kv-request-cache-clear/1"
    assert cleared["preserved_state_pages"] == 1
    assert cache.hash_to_block == {}
    assert physical[0].block_hash is None
    assert cache.state_snapshot("agent-cache-miss")["status"] == "resident"
    assert cache.state_snapshot("agent-cache-miss")["block_ids"] == [physical[0].block_id]

    resumed = cache.attach_state_request(
        "agent-cache-miss",
        "request-after-native-clear",
        block_hashes=hashes,
    )
    assert resumed["accepted"] is True
    assert resumed["hit_tokens"] == len(tokens)
    cache.detach_state_request("request-after-native-clear", resumed["block_ids"])
    assert physical[0].state_ref_cnt == 1


def test_concurrent_resumes_survive_state_eviction_and_release_request_refs():
    cache, physical = _resident_cache(blocks=1)
    cache.open_state("agent-concurrent")
    cache.publish_state(
        "agent-concurrent",
        [physical[0].block_id],
        logical_length=2,
        token_ids=[0, 1],
    )
    cache.release_blocks_by_ids([physical[0].block_id])

    first = cache.attach_state_request("agent-concurrent", "request-a")
    second = cache.attach_state_request("agent-concurrent", "request-b")
    assert first["accepted"] is True
    assert second["accepted"] is True
    assert physical[0].ref_cnt == 3  # state owner + two active continuations

    evicted = cache.evict_state("agent-concurrent", reason="clear")
    assert evicted["status"] == "evicted"
    assert physical[0].state_ref_cnt == 0
    assert physical[0].ref_cnt == 2

    cache.detach_state_request("request-a", first["block_ids"])
    cache.detach_state_request("request-b", second["block_ids"])
    assert physical[0].ref_cnt == 0
    assert not cache.state_kv_manager.get("agent-concurrent").request_ids


def test_state_generation_and_epoch_are_fenced():
    cache, physical = _resident_cache(blocks=1)
    cache.open_state("agent-2", state_epoch=7)
    cache.publish_state(
        "agent-2",
        [physical[0].block_id],
        logical_length=2,
        token_ids=[0, 1],
        state_epoch=7,
    )
    with pytest.raises(StateKVError, match="state_epoch_mismatch"):
        cache.attach_state_request("agent-2", "request-stale-epoch", state_epoch=8, generation=1)
    with pytest.raises(StateKVError, match="state_generation_mismatch"):
        cache.attach_state_request("agent-2", "request-stale-generation", state_epoch=7, generation=0)


def test_state_resume_checks_prompt_block_proof_before_pinning():
    cache, physical = _resident_cache(blocks=1)
    hashes = cache.compute_block_hashes([0, 1])
    cache.open_state("agent-proof")
    cache.publish_state(
        "agent-proof",
        [physical[0].block_id],
        logical_length=2,
        token_ids=[0, 1],
        block_hashes=hashes,
    )
    result = cache.attach_state_request(
        "agent-proof",
        "request-wrong-prompt",
        block_hashes=cache.compute_block_hashes([8, 9]),
    )
    assert result == {
        "accepted": False,
        "reason": "prompt_proof_mismatch",
        "hit_tokens": 0,
    }
    assert physical[0].ref_cnt == 2  # request allocation + state owner only
    events = cache.event_batch()["events"]
    assert events[-1]["type"] == "state_resume_miss"
    assert events[-1]["reason"] == "prompt_proof_mismatch"


def test_state_resume_fallback_reason_is_emitted_for_missing_state():
    cache = KvCacheManager(num_blocks=1, block_size=2, enable_state_kv=True)
    result = cache.attach_state_request("missing", "request-missing")
    assert result == {"accepted": False, "reason": "state_missing", "hit_tokens": 0}
    event = cache.event_batch()["events"][-1]
    assert event["type"] == "state_resume_miss"
    assert event["state_id"] == "missing"
    assert event["request_id"] == "request-missing"
    assert event["reason"] == "state_missing"


def test_state_resume_exposes_only_complete_pages():
    cache, physical = _resident_cache(blocks=2)
    cache.open_state("agent-tail")
    cache.publish_state(
        "agent-tail",
        [block.block_id for block in physical],
        logical_length=3,
        token_ids=[0, 1, 2],
    )
    cache.release_blocks_by_ids([block.block_id for block in physical])
    result = cache.attach_state_request("agent-tail", "request-tail")
    assert result["accepted"] is True
    assert result["hit_tokens"] == 2
    assert result["block_ids"] == [physical[0].block_id]
    cache.detach_state_request("request-tail", result["block_ids"])


def test_partial_page_loss_keeps_longest_contiguous_prefix_and_reports_hit():
    cache, physical = _resident_cache(blocks=3)
    hashes = cache.compute_block_hashes(list(range(6)))
    cache.open_state("agent-partial")
    cache.publish_state(
        "agent-partial", [block.block_id for block in physical],
        logical_length=6, token_ids=list(range(6)), block_hashes=hashes,
    )
    # Simulate allocator eviction of the middle page after state metadata was
    # persisted.  The state manager must retain page 0 and rebuild from page 1.
    cache._release_state_block(physical[1])
    cache.release(physical[1])
    result = cache.attach_state_request(
        "agent-partial", "request-partial", block_hashes=hashes,
    )
    assert result["accepted"] is True
    assert result["hit_tokens"] == 2
    assert result["block_ids"] == [physical[0].block_id]
    snapshot = cache.state_snapshot("agent-partial")
    assert snapshot["logical_length"] == 2
    assert snapshot["status"] == "resident"
    cache.detach_state_request("request-partial", result["block_ids"])


def test_debug_drop_page_leaves_manifest_for_next_physical_scan():
    cache, physical = _resident_cache(blocks=3)
    hashes = cache.compute_block_hashes(list(range(6)))
    cache.open_state("agent-debug-drop")
    cache.publish_state(
        "agent-debug-drop",
        [block.block_id for block in physical],
        logical_length=6,
        token_ids=list(range(6)),
        block_hashes=hashes,
    )
    cache.release_blocks_by_ids([block.block_id for block in physical])

    dropped = cache.state_kv_manager.debug_drop_page("agent-debug-drop", 1)
    assert dropped["status"] == "physical_page_dropped"
    # The mapping still contains the old page until attach performs the
    # contiguous physical scan.
    assert len(cache.state_snapshot("agent-debug-drop")["block_ids"]) == 3
    resumed = cache.attach_state_request(
        "agent-debug-drop", "request-debug-drop", block_hashes=hashes
    )
    assert resumed["accepted"] is True
    assert resumed["hit_tokens"] == 2
    assert cache.state_snapshot("agent-debug-drop")["logical_length"] == 2
    cache.detach_state_request("request-debug-drop", resumed["block_ids"])


def test_partial_resolver_proof_is_valid_for_remaining_contiguous_prefix():
    """A DB resolver may omit hashes after a page was evicted.

    The state still owns the old full hash chain until the attach scan observes
    the missing page.  Supplying only the surviving prefix must therefore
    attach that prefix and truncate the state instead of becoming a false
    proof mismatch.
    """
    cache, physical = _resident_cache(blocks=3)
    hashes = cache.compute_block_hashes(list(range(6)))
    cache.open_state("agent-partial-proof")
    cache.publish_state(
        "agent-partial-proof",
        [block.block_id for block in physical],
        logical_length=6,
        token_ids=list(range(6)),
        block_hashes=hashes,
    )
    cache.release_blocks_by_ids([block.block_id for block in physical])

    cache._release_state_block(physical[1])
    cache.release(physical[1])
    result = cache.attach_state_request(
        "agent-partial-proof",
        "request-partial-proof",
        block_hashes=hashes[:1],
    )

    assert result["accepted"] is True
    assert result["hit_tokens"] == 2
    assert result["block_ids"] == [physical[0].block_id]
    assert cache.state_snapshot("agent-partial-proof")["logical_length"] == 2
    cache.detach_state_request("request-partial-proof", result["block_ids"])


def test_first_page_loss_is_safe_miss_and_drops_all_following_pages():
    cache, physical = _resident_cache(blocks=2)
    hashes = cache.compute_block_hashes(list(range(4)))
    cache.open_state("agent-head-loss")
    cache.publish_state(
        "agent-head-loss",
        [block.block_id for block in physical],
        logical_length=4,
        token_ids=list(range(4)),
        block_hashes=hashes,
    )
    cache.release_blocks_by_ids([block.block_id for block in physical])

    cache._release_state_block(physical[0])
    cache.release(physical[0])
    result = cache.attach_state_request(
        "agent-head-loss", "request-head-loss", block_hashes=hashes
    )

    assert result == {
        "accepted": False,
        "reason": "block_missing",
        "hit_tokens": 0,
    }
    snapshot = cache.state_snapshot("agent-head-loss")
    assert snapshot["status"] == "partial"
    assert snapshot["logical_length"] == 0
    assert snapshot["block_ids"] == []


def test_last_page_loss_truncates_to_the_previous_complete_prefix():
    cache, physical = _resident_cache(blocks=3)
    hashes = cache.compute_block_hashes(list(range(6)))
    cache.open_state("agent-tail-loss")
    cache.publish_state(
        "agent-tail-loss",
        [block.block_id for block in physical],
        logical_length=6,
        token_ids=list(range(6)),
        block_hashes=hashes,
    )
    cache.release_blocks_by_ids([block.block_id for block in physical])

    cache._release_state_block(physical[2])
    cache.release(physical[2])
    result = cache.attach_state_request(
        "agent-tail-loss", "request-tail-loss", block_hashes=hashes
    )

    assert result["accepted"] is True
    assert result["hit_tokens"] == 4
    assert result["block_ids"] == [physical[0].block_id, physical[1].block_id]
    snapshot = cache.state_snapshot("agent-tail-loss")
    assert snapshot["status"] == "resident"
    assert snapshot["logical_length"] == 4
    cache.detach_state_request("request-tail-loss", result["block_ids"])


def test_output_page_loss_keeps_prompt_prefix_for_rebuild():
    """An evicted output page must fall back to the suffix after prompt KV.

    StateKV does not need to know which token came from generation: the
    contiguous physical scan truncates at the first missing page.  Keeping
    the earlier pages lets the next request attach the prompt prefix while
    rebuilding the missing output tail from durable history.
    """
    cache, physical = _resident_cache(blocks=4, block_size=2)
    tokens = list(range(8))
    hashes = cache.compute_block_hashes(tokens)
    cache.open_state("agent-output-page")
    cache.publish_state(
        "agent-output-page",
        [block.block_id for block in physical],
        logical_length=8,
        token_ids=tokens,
        block_hashes=hashes,
    )
    cache.release_blocks_by_ids([block.block_id for block in physical])

    # The last page represents the generated output tail in this synthetic
    # checkpoint.  Drop its physical reference without clearing the state
    # metadata, matching a stale page observed after a cache restart.
    cache._release_state_block(physical[-1])
    cache.release(physical[-1])
    resumed = cache.attach_state_request(
        "agent-output-page", "request-output-page", block_hashes=hashes
    )

    assert resumed["accepted"] is True
    assert resumed["hit_tokens"] == 6
    assert resumed["block_ids"] == [block.block_id for block in physical[:3]]
    assert cache.state_snapshot("agent-output-page")["logical_length"] == 6
    cache.detach_state_request("request-output-page", resumed["block_ids"])


def test_state_clear_turns_resident_state_into_safe_miss():
    cache, physical = _resident_cache(blocks=1)
    cache.open_state("agent-3")
    cache.publish_state("agent-3", [physical[0].block_id], logical_length=2, token_ids=[0, 1])
    cache.release_blocks_by_ids([physical[0].block_id])

    cache.clear_prefix_cache()
    state = cache.state_snapshot("agent-3")
    assert state["status"] == "evicted"
    assert state["block_ids"] == []
    assert cache.attach_state_request("agent-3", "request-after-clear")["accepted"] is False


def test_allocator_pressure_evicts_oldest_inactive_state_and_emits_event():
    cache = KvCacheManager(num_blocks=2, block_size=2, enable_state_kv=True)
    first = cache.allocate_blocks(1)
    assert first is not None
    cache.open_state("agent-old")
    cache.publish_state("agent-old", [first[0].block_id], logical_length=2)
    cache.release_blocks_by_ids([first[0].block_id])
    cache.park_state("agent-old")

    # The only page is state-owned and therefore absent from the ordinary
    # free queue.  A new request must reclaim the parked state before it can
    # allocate a page, and the state must become a safe miss.
    replacement = cache.allocate_blocks(2)
    assert replacement is not None
    assert cache.state_snapshot("agent-old")["status"] == "evicted"
    assert cache.state_snapshot("agent-old")["block_ids"] == []
    events = cache.event_batch()["events"]
    evictions = [event for event in events if event["type"] == "state_evicted"]
    assert evictions[-1]["state_id"] == "agent-old"
    assert evictions[-1]["reason"] == "capacity"


def test_release_state_rejects_active_request_without_leaking_request_mapping():
    cache, physical = _resident_cache(blocks=1)
    cache.open_state("agent-active")
    cache.publish_state("agent-active", [physical[0].block_id], logical_length=2)
    cache.release_blocks_by_ids([physical[0].block_id])

    resumed = cache.attach_state_request("agent-active", "request-active")
    assert resumed["accepted"] is True
    with pytest.raises(StateKVError, match="state_has_active_requests"):
        cache.release_state("agent-active")

    cache.detach_state_request("request-active", resumed["block_ids"])
    released = cache.release_state("agent-active")
    assert released["status"] == "released"
    assert physical[0].ref_cnt == 0


def test_runtime_epoch_fence_releases_stale_state_owner_refs():
    cache, physical = _resident_cache(blocks=1)
    cache.open_state("agent-runtime")
    cache.publish_state("agent-runtime", [physical[0].block_id], logical_length=2)
    cache.release_blocks_by_ids([physical[0].block_id])
    cache._runtime_epoch = "new-runtime"

    with pytest.raises(StateKVError, match="runtime_epoch_mismatch"):
        cache.attach_state_request("agent-runtime", "request-runtime")
    snapshot = cache.state_snapshot("agent-runtime")
    assert snapshot["status"] == "evicted"
    assert snapshot["block_ids"] == []
    assert physical[0].ref_cnt == 0


def test_restart_epoch_reconciles_persisted_state_as_safe_partial_miss():
    old_cache, old_physical = _resident_cache(blocks=1)
    old_cache.open_state("agent-restart", state_epoch=3)
    old_cache.publish_state(
        "agent-restart",
        [old_physical[0].block_id],
        logical_length=2,
        token_ids=[0, 1],
        state_epoch=3,
    )
    old_cache.release_blocks_by_ids([old_physical[0].block_id])
    persisted = old_cache.state_snapshot()

    new_cache = KvCacheManager(
        num_blocks=1,
        block_size=2,
        enable_prefix_cache=True,
        enable_state_kv=True,
    )
    new_physical = new_cache.allocate_blocks(1)
    assert new_physical is not None
    new_cache.open_state("agent-restart", state_epoch=3)
    new_cache.publish_state(
        "agent-restart",
        [new_physical[0].block_id],
        logical_length=2,
        token_ids=[0, 1],
        state_epoch=3,
    )
    new_cache.release_blocks_by_ids([new_physical[0].block_id])
    result = new_cache.reconcile_states(persisted)

    assert result["changed_state_ids"] == ["agent-restart"]
    snapshot = new_cache.state_snapshot("agent-restart")
    assert snapshot["status"] == "partial"
    assert snapshot["block_ids"] == []
    assert snapshot["logical_length"] == 0
    assert snapshot["owner_ref_count"] == 0
    assert new_physical[0].ref_cnt == 0


def test_state_reconcile_accepts_local_snapshot_mapping_without_false_partial():
    cache, physical = _resident_cache(blocks=1)
    cache.open_state("agent-reconcile")
    cache.publish_state("agent-reconcile", [physical[0].block_id], logical_length=2, token_ids=[0, 1])
    snapshot = cache.state_snapshot()

    result = cache.reconcile_states(snapshot)
    assert result == {"changed_state_ids": [], "count": 0}
    assert cache.state_snapshot("agent-reconcile")["status"] == "resident"


def test_state_reconcile_fences_stale_generation_and_missing_state():
    cache, physical = _resident_cache(blocks=2)
    cache.open_state("agent-stale")
    cache.publish_state("agent-stale", [physical[0].block_id], logical_length=2, token_ids=[0, 1])
    cache.release_blocks_by_ids([physical[0].block_id])
    cache.open_state("agent-missing")
    cache.publish_state("agent-missing", [physical[1].block_id], logical_length=2, token_ids=[2, 3])
    cache.release_blocks_by_ids([physical[1].block_id])

    result = cache.reconcile_states(
        {
            "states": {
                "agent-stale": {
                    "runtime_epoch": cache.runtime_epoch,
                    "state_epoch": 0,
                    "generation": 0,
                }
            }
        }
    )
    assert result["changed_state_ids"] == ["agent-stale", "agent-missing"]
    assert cache.state_snapshot("agent-stale")["status"] == "partial"
    assert cache.state_snapshot("agent-missing")["status"] == "partial"


def test_state_kv_switch_is_explicit_and_capability_is_address_free():
    disabled = KvCacheManager(num_blocks=1, block_size=2, enable_state_kv=False)
    assert disabled.capability()["state_kv"]["enabled"] is False
    with pytest.raises(StateKVError, match="state_kv_disabled"):
        disabled.open_state("disabled")

    enabled = KvCacheManager(num_blocks=1, block_size=2, enable_state_kv=True)
    capability = enabled.capability()
    assert capability["state_kv"] == {
        "enabled": True,
        "protocol": "pypto-state-kv/1",
        "ownership": "request+state",
        "layout": "contiguous-pages",
        "lossless": True,
        "partial_eviction": "truncate-to-contiguous-prefix",
    }


def test_scheduler_publishes_state_before_releasing_request_pages():
    cache, physical = _resident_cache(blocks=1)
    # Treat the page as a newly allocated request page; it has one request ref
    # and is not yet owned by a state.
    cache.release_blocks_by_ids([physical[0].block_id])
    physical = cache.allocate_blocks(1)
    assert physical is not None
    request = Request(
        request_id="request-publish",
        prompt_token_ids=[11, 12],
        max_new_tokens=2,
        allocated_block_ids=[physical[0].block_id],
        state_id="agent-publish",
        state_epoch=2,
    )
    scheduler = Scheduler(SchedulerConfig(max_seq_len=8), cache)
    scheduler.requests[request.request_id] = request
    scheduler.finish_request(request.request_id, RequestStatus.FINISHED_LENGTH)
    state = cache.state_snapshot("agent-publish")
    assert state["status"] == "parked"
    assert state["generation"] == 1
    assert physical[0].state_ref_cnt == 1
    assert physical[0].ref_cnt == 1


def test_length_finish_defaults_to_prompt_pages_until_output_replay_is_proven():
    cache, physical = _resident_cache(blocks=2, block_size=2)
    request = Request(
        request_id="request-length-boundary",
        prompt_token_ids=[11, 12],
        output_token_ids=[13, 14],
        max_new_tokens=2,
        allocated_block_ids=[block.block_id for block in physical],
        state_id="agent-length-boundary",
    )
    scheduler = Scheduler(SchedulerConfig(max_seq_len=8), cache)
    scheduler.requests[request.request_id] = request
    scheduler.finish_request(request.request_id, RequestStatus.FINISHED_LENGTH)

    state = cache.state_snapshot("agent-length-boundary")
    assert state["logical_length"] == 2
    assert state["block_ids"] == [physical[0].block_id]
    assert state["block_hashes"] == [
        block_hash.hex() for block_hash in cache.compute_block_hashes(request.prompt_token_ids)
    ]
    assert physical[0].state_ref_cnt == 1
    assert physical[1].state_ref_cnt == 0


def test_eos_finish_defaults_to_prompt_pages_until_output_replay_is_proven():
    cache, physical = _resident_cache(blocks=2, block_size=2)
    request = Request(
        request_id="request-eos-boundary",
        prompt_token_ids=[11, 12],
        output_token_ids=[13, 14],
        max_new_tokens=2,
        allocated_block_ids=[block.block_id for block in physical],
        state_id="agent-eos-boundary",
    )
    scheduler = Scheduler(SchedulerConfig(max_seq_len=8), cache)
    scheduler.requests[request.request_id] = request
    scheduler.finish_request(request.request_id, RequestStatus.FINISHED_EOS)

    state = cache.state_snapshot("agent-eos-boundary")
    assert state["logical_length"] == 2
    assert state["block_ids"] == [physical[0].block_id]
    assert state["block_hashes"] == [
        block_hash.hex() for block_hash in cache.compute_block_hashes(request.prompt_token_ids)
    ]
    assert physical[0].state_ref_cnt == 1
    assert physical[1].state_ref_cnt == 0


def test_scheduler_releases_source_generation_after_target_publish():
    cache, physical = _resident_cache(blocks=2)
    cache.open_state("source")
    cache.publish_state("source", [physical[0].block_id], logical_length=2, token_ids=[1, 2])
    cache.release_blocks_by_ids([physical[0].block_id])
    cache.release_blocks_by_ids([physical[1].block_id])

    # A new request resumes source and allocates a second page for target.
    resumed = cache.attach_state_request("source", "request-advance")
    assert resumed["accepted"] is True
    new_block = cache.allocate_blocks(1)
    assert new_block is not None
    request = Request(
        request_id="request-advance",
        prompt_token_ids=[1, 2, 3, 4],
        max_new_tokens=1,
        cached_block_ids=resumed["block_ids"],
        allocated_block_ids=[new_block[0].block_id],
        state_id="target",
        state_source_id="source",
        state_kv_attached=True,
    )
    scheduler = Scheduler(SchedulerConfig(max_seq_len=8), cache)
    scheduler.requests[request.request_id] = request
    scheduler.finish_request(request.request_id, RequestStatus.FINISHED_LENGTH)

    assert cache.state_snapshot("source")["status"] == "evicted"
    assert cache.state_snapshot("target")["status"] == "parked"
    assert cache.state_snapshot("target")["generation"] == 1
    assert all(cache.blocks[block_id].state_ref_cnt == 1 for block_id in (physical[0].block_id, new_block[0].block_id))


def test_abort_releases_request_ref_without_publishing_or_evicting_state():
    cache, physical = _resident_cache(blocks=1)
    cache.open_state("agent-abort")
    cache.publish_state("agent-abort", [physical[0].block_id], logical_length=2, token_ids=[1, 2])
    cache.release_blocks_by_ids([physical[0].block_id])
    resumed = cache.attach_state_request("agent-abort", "request-abort")
    assert resumed["accepted"] is True

    request = Request(
        request_id="request-abort",
        prompt_token_ids=[1, 2],
        max_new_tokens=2,
        cached_block_ids=resumed["block_ids"],
        state_id="agent-abort",
        state_generation=resumed["generation"],
        state_kv_attached=True,
    )
    scheduler = Scheduler(SchedulerConfig(max_seq_len=8), cache)
    scheduler.requests[request.request_id] = request
    scheduler.abort_request(request.request_id)

    state = cache.state_snapshot("agent-abort")
    assert state["status"] == "resident"
    assert state["generation"] == 1
    assert state["owner_ref_count"] == 1
    assert physical[0].ref_cnt == 1
    assert request.request_id not in scheduler.requests


def test_grouped_state_owns_and_evicts_all_cache_families():
    cache = KvCacheManager(enable_prefix_cache=True, enable_state_kv=True)
    cache.init_groups(
        (
            KVCacheGroupSpec("ori", (0,), KVCacheSpec(2, 1), 4, num_blocks=4),
            KVCacheGroupSpec("mtp", (1,), KVCacheSpec(2, 1), 4, num_blocks=4),
        ),
        max_batch_size=1,
    )
    tables = cache.ensure_group_blocks("producer", 4, partition=0)
    cache.open_state("grouped")
    cache.publish_state(
        "grouped", [], logical_length=4,
        block_ids_by_group=tables, group_partition=0,
    )
    cache.release_all_group_requests("producer")
    result = cache.attach_state_request("grouped", "grouped-request", group_partition=0)
    assert result["accepted"] is True
    assert result["hit_tokens"] == 4
    cache.detach_state_request("grouped-request")
    cache.evict_state("grouped", reason="test")
    assert all(block.ref_cnt == 0 for pool in cache._group_pools.values() for block in pool.blocks)


def test_grouped_manifest_preserves_each_cache_family_for_state_resume():
    cache = KvCacheManager(enable_prefix_cache=True, enable_state_kv=True)
    cache.init_groups(
        (
            KVCacheGroupSpec("ori", (0,), KVCacheSpec(2, 1), 8, num_blocks=8),
            KVCacheGroupSpec("mtp", (1,), KVCacheSpec(2, 1), 8, num_blocks=8),
        ),
        max_batch_size=1,
    )
    token_ids = [1, 2, 3, 4]
    tables = cache.ensure_group_blocks("manifest-producer", len(token_ids), partition=0)
    hashes = cache.compute_group_block_hashes(token_ids)
    manifest = cache.build_manifest(
        token_ids,
        group_block_hashes=hashes,
        group_block_ids=tables,
        group_partition=0,
    )
    assert manifest["blocks"] == []
    assert set(manifest["groups"]) == {"ori", "mtp"}
    assert all(len(rows) == 2 for rows in manifest["groups"].values())
    assert manifest["cache_partition"] == 0
    cache.release_all_group_requests("manifest-producer")


def test_grouped_partial_resolver_proof_is_valid_for_surviving_pages():
    cache = KvCacheManager(enable_prefix_cache=True, enable_state_kv=True)
    cache.init_groups(
        (
            KVCacheGroupSpec("ori", (0,), KVCacheSpec(2, 1), 8, num_blocks=8),
            KVCacheGroupSpec("mtp", (1,), KVCacheSpec(2, 1), 8, num_blocks=8),
        ),
        max_batch_size=1,
    )
    tables = cache.ensure_group_blocks("grouped-proof-producer", 6, partition=0)
    hashes = cache.compute_group_block_hashes(list(range(6)))
    cache.open_state("grouped-proof")
    cache.publish_state(
        "grouped-proof",
        [],
        logical_length=6,
        block_ids_by_group=tables,
        group_partition=0,
        block_hashes_by_group=hashes,
    )
    cache.release_all_group_requests("grouped-proof-producer")
    for name in tables:
        missing = cache._group_pools[name].block_from_local_id(0, tables[name][1])
        cache._release_state_block(missing)
        cache.release(missing)
    result = cache.attach_state_request(
        "grouped-proof",
        "grouped-proof-request",
        group_partition=0,
        block_hashes_by_group={name: values[:1] for name, values in hashes.items()},
    )
    assert result["accepted"] is True
    assert result["hit_tokens"] == 2
    assert cache.state_snapshot("grouped-proof")["logical_length"] == 2
    cache.detach_state_request("grouped-proof-request")


def test_grouped_state_adoption_grows_scheduler_table_for_suffix():
    cache = KvCacheManager(enable_prefix_cache=True, enable_state_kv=True)
    cache.init_groups(
        (
            KVCacheGroupSpec("ori", (0,), KVCacheSpec(2, 1), 8, num_blocks=8),
            KVCacheGroupSpec("mtp", (1,), KVCacheSpec(2, 1), 8, num_blocks=8),
        ),
        max_batch_size=1,
    )
    tables = cache.ensure_group_blocks("producer-2", 4, partition=0)
    cache.open_state("grouped-adopt")
    cache.publish_state(
        "grouped-adopt", [], logical_length=4,
        block_ids_by_group=tables, group_partition=0,
    )
    cache.release_all_group_requests("producer-2")
    resumed = cache.attach_state_request("grouped-adopt", "suffix-request", group_partition=0)
    assert resumed["accepted"] is True
    request = Request(
        request_id="suffix-request",
        prompt_token_ids=[1, 2, 3, 4, 5, 6],        max_new_tokens=1,
        num_computed_tokens=resumed["hit_tokens"],
        allocated_group_block_ids=resumed["block_ids_by_group"],
        cache_partition=resumed["group_partition"],
        prefix_cache_hit_tokens=resumed["hit_tokens"],
        external_prefix_plan=True,
        state_id="grouped-adopt",
        state_generation=resumed["generation"],
        state_kv_attached=True,
        state_group_kv_attached=True,
    )
    scheduler = Scheduler(SchedulerConfig(max_seq_len=16, max_num_scheduled_tokens=16), cache)
    scheduler.add_request(request)
    output = scheduler.schedule()
    assert output.scheduled_requests
    scheduled = output.scheduled_requests[0]
    assert len(scheduled.block_ids_by_group["ori"]) == 3
    assert len(scheduled.block_ids_by_group["mtp"]) == 3
    scheduler.finish_request(request.request_id, RequestStatus.FINISHED_LENGTH)
    snapshot = cache.state_snapshot("grouped-adopt")
    assert snapshot["status"] == "parked"
    assert len(snapshot["block_ids_by_group"]["ori"]) == 3
    assert all(
        block.state_ref_cnt == 1
        for pool in cache._group_pools.values()
        for block in pool.blocks
        if block.ref_cnt > 0
    )
