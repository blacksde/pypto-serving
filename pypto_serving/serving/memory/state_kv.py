# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. PyPTO Serving is distributed without any warranty.

"""Lossless state-owned KV lifetime management.

The state registry owns complete, contiguous cache pages after a request
finishes.  A state can therefore be attached to a later request and skip the
already materialized prefix.  Every state operation preserves token order and
the full history; when a page disappears the manifest is truncated at the
first missing page and the caller rebuilds the suffix from the durable
history.
"""

from __future__ import annotations

import hashlib
import threading
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Iterable

if TYPE_CHECKING:
    from .kv_cache import KVCacheBlock, KvCacheManager


class StateKVError(ValueError):
    """Raised when a state operation would violate generation or ownership rules."""


@dataclass(slots=True)
class StateOwnerRef:
    """The immutable page set owned by one state generation."""

    state_id: str
    state_epoch: int
    generation: int
    block_ids: tuple[int, ...]
    logical_length: int
    block_ids_by_group: dict[str, tuple[int, ...]] = field(default_factory=dict)
    group_partition: int | None = None


@dataclass(slots=True)
class StateKVEntry:
    """Metadata for a state whose pages may survive request completion."""

    state_id: str
    state_epoch: int
    runtime_epoch: str
    cache_namespace: str
    generation: int = 0
    logical_length: int = 0
    logical_token_digest: str = ""
    block_ids: tuple[int, ...] = ()
    block_hashes: tuple[str, ...] = ()
    # Grouped/MTP/EAGLE caches use local IDs within one stable partition.
    # The mapping is committed atomically with the default page set.
    block_ids_by_group: dict[str, tuple[int, ...]] = field(default_factory=dict)
    block_hashes_by_group: dict[str, tuple[str, ...]] = field(default_factory=dict)
    group_partition: int | None = None
    status: str = "open"
    owner_ref_count: int = 0
    last_access_ns: int = field(default_factory=time.monotonic_ns)
    request_ids: set[str] = field(default_factory=set, repr=False)

    @property
    def retained_length(self) -> int:
        return self.logical_length

    @property
    def resident(self) -> bool:
        return self.status in {"open", "resident", "parked"} and bool(
            self.block_ids or self.block_ids_by_group
        )

    def snapshot(self) -> dict:
        return {
            "state_id": self.state_id,
            "state_epoch": self.state_epoch,
            "runtime_epoch": self.runtime_epoch,
            "cache_namespace": self.cache_namespace,
            "generation": self.generation,
            "logical_length": self.logical_length,
            "logical_token_digest": self.logical_token_digest,
            "block_ids": list(self.block_ids),
            "block_hashes": list(self.block_hashes),
            "block_ids_by_group": {
                name: list(block_ids) for name, block_ids in self.block_ids_by_group.items()
            },
            "block_hashes_by_group": {
                name: list(block_hashes) for name, block_hashes in self.block_hashes_by_group.items()
            },
            "group_partition": self.group_partition,
            "status": self.status,
            "owner_ref_count": self.owner_ref_count,
            "retained_length": self.retained_length,
            "resident": self.resident,
            "last_access_ns": self.last_access_ns,
        }


class StateKVManager:
    """Own state-to-page mappings independently of request references.

    A state operation is serialized under one lock.  Page ref-count changes
    are delegated to :class:`KvCacheManager`, so the existing allocator keeps
    its single free-queue invariant.  The manager supports default and grouped
    page sets, with one common contiguous prefix boundary for every group.
    """

    def __init__(self, cache: "KvCacheManager", *, enabled: bool = False) -> None:
        self.cache = cache
        self.enabled = bool(enabled)
        self._lock = threading.RLock()
        self._states: dict[str, StateKVEntry] = {}
        self._request_states: dict[str, str] = {}
        self._request_refs: dict[str, tuple[KVCacheBlock, ...]] = {}
        self._grouped_requests: set[str] = set()

    def _require_enabled(self) -> None:
        if not self.enabled:
            raise StateKVError("state_kv_disabled")

    @property
    def states(self) -> dict[str, StateKVEntry]:
        """Return the live registry for diagnostics; callers must not mutate it."""
        return self._states

    def get(self, state_id: str) -> StateKVEntry | None:
        with self._lock:
            return self._states.get(state_id)

    def record_resume_miss(self, state_id: str, request_id: str, reason: str) -> None:
        """Publish a structured attach fallback for diagnostics and gates."""
        with self._lock:
            self._emit_resume_miss(state_id, request_id, reason)

    def open_state(
        self,
        state_id: str,
        *,
        state_epoch: int = 0,
        generation: int | None = None,
    ) -> dict:
        """Create or validate a state and return its address-free snapshot."""
        self._require_enabled()
        if not isinstance(state_id, str) or not state_id:
            raise StateKVError("state_id must be a non-empty string")
        if state_epoch < 0:
            raise StateKVError("state_epoch must be non-negative")
        with self._lock:
            entry = self._states.get(state_id)
            if entry is None:
                entry = StateKVEntry(
                    state_id=state_id,
                    state_epoch=int(state_epoch),
                    runtime_epoch=self.cache.runtime_epoch,
                    cache_namespace=self.cache.cache_namespace,
                )
                self._states[state_id] = entry
                self._emit("state_opened", entry)
            else:
                self._validate_identity(entry, state_epoch=state_epoch, generation=generation)
                entry.last_access_ns = time.monotonic_ns()
            return entry.snapshot()

    def attach_request(
        self,
        state_id: str,
        request_id: str,
        *,
        state_epoch: int | None = None,
        generation: int | None = None,
        block_hashes: Iterable[bytes | str] | None = None,
        block_hashes_by_group: dict[str, Iterable[bytes | str]] | None = None,
        group_partition: int | None = None,
    ) -> dict:
        """Acquire request refs for all resident pages of a state."""
        self._require_enabled()
        if not request_id:
            raise StateKVError("request_id must be non-empty")
        with self._lock:
            entry = self._states.get(state_id)
            if entry is None:
                self._emit_resume_miss(state_id, request_id, "state_missing")
                return {"accepted": False, "reason": "state_missing", "hit_tokens": 0}
            self._validate_identity(entry, state_epoch=state_epoch, generation=generation)
            if entry.status in {"evicted", "released", "partial"}:
                self._emit_resume_miss(state_id, request_id, entry.status)
                return {"accepted": False, "reason": entry.status, "hit_tokens": 0}
            if not entry.block_ids and not entry.block_ids_by_group:
                self._emit_resume_miss(state_id, request_id, "state_empty")
                return {"accepted": False, "reason": "state_empty", "hit_tokens": 0}
            if request_id in self._request_states:
                raise StateKVError("request_already_attached")
            if entry.block_ids_by_group:
                return self._attach_grouped_request_locked(
                    entry,
                    request_id,
                    state_epoch=state_epoch,
                    generation=generation,
                    block_hashes_by_group=block_hashes_by_group,
                    group_partition=group_partition,
                )
            # The scheduler can resume only complete pages.  Keep a partial
            # tail state-owned for future publication, but do not expose it as
            # a computed prefix or start prefill in the middle of a page.
            supplied_hashes = tuple(self._hash_text(value) for value in block_hashes or ())
            if any(entry.block_hashes):
                # The Gateway resolver may intentionally send only the
                # longest contiguous prefix that is still resident.  Do not
                # require hashes for pages that the resolver already
                # observed as evicted; those pages are handled by the
                # physical-page scan below and the state is truncated there.
                # A completely missing proof remains a safe miss when the
                # state has persisted hashes.
                if not supplied_hashes:
                    self._emit_resume_miss(state_id, request_id, "prompt_proof_mismatch")
                    return {
                        "accepted": False,
                        "reason": "prompt_proof_mismatch",
                        "hit_tokens": 0,
                    }
                if len(supplied_hashes) > len(entry.block_hashes):
                    self._emit_resume_miss(state_id, request_id, "prompt_proof_mismatch")
                    return {
                        "accepted": False,
                        "reason": "prompt_proof_mismatch",
                        "hit_tokens": 0,
                    }
                for index, expected in enumerate(entry.block_hashes[:len(supplied_hashes)]):
                    if expected and supplied_hashes[index] != expected:
                        self._emit_resume_miss(state_id, request_id, "prompt_proof_mismatch")
                        return {
                            "accepted": False,
                            "reason": "prompt_proof_mismatch",
                            "hit_tokens": 0,
                        }
            usable_block_count = min(len(entry.block_ids), self._default_full_page_count(entry))
            if any(entry.block_hashes):
                # A shorter resolver proof is also an explicit upper bound on
                # what this request may attach.  This prevents a stale but
                # physically resident page after the proof boundary from
                # being reused without a durable hash proof.
                usable_block_count = min(usable_block_count, len(supplied_hashes))
                if usable_block_count < len(entry.block_ids):
                    self._truncate_to_prefix_locked(
                        entry, usable_block_count, reason="resolver_prefix"
                    )
            if usable_block_count <= 0:
                self._emit_resume_miss(state_id, request_id, "state_no_full_page")
                return {"accepted": False, "reason": "state_no_full_page", "hit_tokens": 0}
            usable_block_ids = entry.block_ids[:usable_block_count]
            blocks: list[KVCacheBlock] = []
            for index, block_id in enumerate(usable_block_ids):
                block = self._block(block_id)
                if block is None or block.ref_cnt <= 0:
                    for pinned in blocks:
                        self.cache.release(pinned)
                    self._truncate_to_prefix_locked(entry, index, reason="block_missing")
                    if index == 0:
                        self._emit_resume_miss(state_id, request_id, "block_missing")
                        return {"accepted": False, "reason": "block_missing", "hit_tokens": 0}
                    # The valid prefix remains state-owned and is attachable
                    # for this request; the caller pre-fills the suffix.
                    usable_block_ids = entry.block_ids
                    blocks = []
                    for prefix_id in usable_block_ids:
                        prefix_block = self._block(prefix_id)
                        if prefix_block is None or prefix_block.ref_cnt <= 0:
                            self._emit_resume_miss(state_id, request_id, "block_missing")
                            return {"accepted": False, "reason": "block_missing", "hit_tokens": 0}
                        self.cache._acquire_block_ref(prefix_block)
                        blocks.append(prefix_block)
                    break
                self.cache._acquire_block_ref(block)
                blocks.append(block)
            entry.request_ids.add(request_id)
            self._request_states[request_id] = state_id
            self._request_refs[request_id] = tuple(blocks)
            entry.last_access_ns = time.monotonic_ns()
            # Keep resume observable at the state boundary.  This event is
            # deliberately address-free and carries only the amount of KV
            # that was accepted for this request; the P6 runner uses it to
            # prove that an ON replay actually exercised state-owned KV.
            self._emit(
                "state_resumed",
                entry,
                request_id=request_id,
                hit_tokens=len(usable_block_ids) * self.cache.block_size,
            )
            return {
                "accepted": True,
                "reason": "ok",
                "state_id": state_id,
                "state_epoch": entry.state_epoch,
                "generation": entry.generation,
                "block_ids": [block.block_id for block in blocks],
                "hit_tokens": len(usable_block_ids) * self.cache.block_size,
                "logical_length": entry.logical_length,
            }

    def detach_request(self, request_id: str, block_ids: Iterable[int] = ()) -> None:
        """Release request refs while keeping the state owner ref alive."""
        with self._lock:
            state_id = self._request_states.pop(request_id, None)
            if state_id is None:
                return
            entry = self._states.get(state_id)
            if entry is not None:
                entry.request_ids.discard(request_id)
                entry.last_access_ns = time.monotonic_ns()
            refs = self._request_refs.pop(request_id, ())
            if request_id in self._grouped_requests:
                self._grouped_requests.discard(request_id)
                self.cache.release_all_group_requests(request_id)
            elif refs:
                for block in refs:
                    self.cache.release(block)
            else:
                for block_id in block_ids:
                    block = self._block(block_id)
                    if block is not None:
                        self.cache.release(block)

    def _default_full_page_count(self, entry: StateKVEntry) -> int:
        return min(len(entry.block_ids), entry.logical_length // self.cache.block_size)

    def _validate_group_block_ids(
        self,
        block_ids_by_group: dict[str, Iterable[int]] | None,
        partition: int | None,
    ) -> dict[str, tuple[int, ...]]:
        if not block_ids_by_group:
            return {}
        if not self.cache.has_groups:
            raise StateKVError("grouped_state_requires_group_cache")
        if partition is None:
            raise StateKVError("group_partition_required")
        result = {
            str(name): tuple(dict.fromkeys(int(block_id) for block_id in block_ids))
            for name, block_ids in block_ids_by_group.items()
        }
        configured = set(self.cache.group_names)
        if set(result) != configured:
            raise StateKVError("group_state_requires_all_cache_groups")
        for name, block_ids in result.items():
            pool = self.cache._group_pools[name]
            if not 0 <= int(partition) < pool.spec.num_partitions:
                raise StateKVError("invalid_group_partition")
            for block_id in block_ids:
                try:
                    block = pool.block_from_local_id(int(partition), block_id)
                except (IndexError, ValueError) as error:
                    raise StateKVError(f"invalid_group_block:{name}:{block_id}") from error
                if block.ref_cnt <= 0:
                    raise StateKVError(f"group_block_not_resident:{name}:{block_id}")
        lengths = {len(block_ids) for block_ids in result.values()}
        if len(lengths) > 1:
            raise StateKVError("group_state_page_count_mismatch")
        return result

    def _group_physical_ids(
        self,
        block_ids_by_group: dict[str, tuple[int, ...]],
        partition: int | None,
    ) -> dict[tuple[str, int], KVCacheBlock]:
        """Resolve grouped local IDs without assuming IDs are globally unique.

        Every cache family owns its own physical namespace, so ``block_id=0``
        may legitimately occur in more than one group.  The group name is
        part of the key and also makes ownership diffs deterministic.
        """
        if not block_ids_by_group:
            return {}
        assert partition is not None
        return {
            (name, block_id): self.cache._group_pools[name].block_from_local_id(partition, block_id)
            for name, block_ids in block_ids_by_group.items()
            for block_id in block_ids
        }

    def _entry_group_physical_ids(self, entry: StateKVEntry) -> dict[tuple[str, int], KVCacheBlock]:
        return self._group_physical_ids(entry.block_ids_by_group, entry.group_partition)

    def _attach_grouped_request_locked(
        self,
        entry: StateKVEntry,
        request_id: str,
        *,
        state_epoch: int | None,
        generation: int | None,
        block_hashes_by_group: dict[str, Iterable[bytes | str]] | None,
        group_partition: int | None,
    ) -> dict:
        if group_partition is not None and entry.group_partition != group_partition:
            self._emit_resume_miss(entry.state_id, request_id, "group_partition_mismatch")
            return {"accepted": False, "reason": "group_partition_mismatch", "hit_tokens": 0}
        supplied = {
            name: tuple(self._hash_text(value) for value in values)
            for name, values in (block_hashes_by_group or {}).items()
        }
        for name, expected_values in entry.block_hashes_by_group.items():
            actual = supplied.get(name, ())
            # As with the default cache, a resolver can provide a shorter
            # valid prefix after grouped page eviction.  Validate the proof
            # that was supplied and let the contiguous physical scan truncate
            # the remaining pages.  Missing proof for a persisted group is
            # still rejected because attaching unproved pages is unsafe.
            if not any(expected_values):
                continue
            if not actual or len(actual) > len(expected_values):
                self._emit_resume_miss(entry.state_id, request_id, "prompt_proof_mismatch")
                return {"accepted": False, "reason": "prompt_proof_mismatch", "hit_tokens": 0}
            if any(expected and actual[index] != expected
                   for index, expected in enumerate(expected_values[:len(actual)])):
                self._emit_resume_miss(entry.state_id, request_id, "prompt_proof_mismatch")
                return {"accepted": False, "reason": "prompt_proof_mismatch", "hit_tokens": 0}
        full_page_count = min(len(group_ids) for group_ids in entry.block_ids_by_group.values())
        page_count = full_page_count
        if any(any(values) for values in entry.block_hashes_by_group.values()):
            page_count = min(
                page_count,
                *(len(supplied.get(name, ())) for name in entry.block_ids_by_group),
            )
            if page_count <= 0:
                self._emit_resume_miss(entry.state_id, request_id, "state_no_full_page")
                return {"accepted": False, "reason": "state_no_full_page", "hit_tokens": 0}
            if page_count < full_page_count:
                self._truncate_to_prefix_locked(entry, page_count, reason="resolver_prefix")
        physical = self._group_physical_ids(
            {name: ids[:page_count] for name, ids in entry.block_ids_by_group.items()},
            entry.group_partition,
        )
        if not physical:
            self._emit_resume_miss(entry.state_id, request_id, "group_block_missing")
            return {"accepted": False, "reason": "group_block_missing", "hit_tokens": 0}
        valid_pages = page_count
        for index in range(page_count):
            page_ids = {
                name: (ids[index],) for name, ids in entry.block_ids_by_group.items()
            }
            page_physical = self._group_physical_ids(page_ids, entry.group_partition)
            if any(block.ref_cnt <= 0 for block in page_physical.values()):
                valid_pages = index
                break
        if valid_pages < page_count:
            self._truncate_to_prefix_locked(entry, valid_pages, reason="group_block_missing")
            if valid_pages == 0:
                self._emit_resume_miss(entry.state_id, request_id, "group_block_missing")
                return {"accepted": False, "reason": "group_block_missing", "hit_tokens": 0}
            physical = self._group_physical_ids(
                {name: ids[:page_count] for name, ids in entry.block_ids_by_group.items()},
                entry.group_partition,
            )
            page_count = valid_pages
        if any(block.ref_cnt <= 0 for block in physical.values()):
            self._emit_resume_miss(entry.state_id, request_id, "group_block_missing")
            return {"accepted": False, "reason": "group_block_missing", "hit_tokens": 0}
        alignment = self.cache.group_prefix_cache_alignment
        hit_tokens = min(page_count * alignment, (entry.logical_length // alignment) * alignment)
        adopted_group_ids = {
            name: tuple(ids[:page_count])
            for name, ids in entry.block_ids_by_group.items()
        }
        self.cache.adopt_group_request(
            request_id,
            adopted_group_ids,
            entry.group_partition if group_partition is None else group_partition,
            logical_tokens=hit_tokens,
        )
        for block in physical.values():
            self.cache._acquire_block_ref(block)
        entry.request_ids.add(request_id)
        self._request_states[request_id] = entry.state_id
        self._request_refs[request_id] = tuple(physical.values())
        self._grouped_requests.add(request_id)
        entry.last_access_ns = time.monotonic_ns()
        self._emit("state_resumed", entry, request_id=request_id, hit_tokens=hit_tokens)
        return {
            "accepted": True,
            "reason": "ok",
            "state_id": entry.state_id,
            "state_epoch": entry.state_epoch,
            "generation": entry.generation,
            "block_ids_by_group": {
                name: list(ids) for name, ids in adopted_group_ids.items()
            },
            "group_partition": entry.group_partition,
            "hit_tokens": hit_tokens,
            "logical_length": entry.logical_length,
        }

    def publish_turn(
        self,
        state_id: str,
        block_ids: Iterable[int],
        *,
        logical_length: int,
        token_ids: Iterable[int] | None = None,
        block_hashes: Iterable[bytes | str] | None = None,
        state_epoch: int | None = None,
        generation: int | None = None,
        block_ids_by_group: dict[str, Iterable[int]] | None = None,
        group_partition: int | None = None,
        block_hashes_by_group: dict[str, Iterable[bytes | str]] | None = None,
    ) -> dict:
        """Atomically replace the state-owned page set with a new generation."""
        self._require_enabled()
        if logical_length < 0:
            raise StateKVError("logical_length must be non-negative")
        with self._lock:
            entry = self._states.get(state_id)
            if entry is None:
                self.open_state(state_id, state_epoch=state_epoch or 0)
                entry = self._states[state_id]
            self._validate_identity(entry, state_epoch=state_epoch, generation=generation)
            new_ids = tuple(dict.fromkeys(int(block_id) for block_id in block_ids))
            new_group_ids = self._validate_group_block_ids(
                block_ids_by_group, group_partition,
            )
            if new_ids and new_group_ids:
                raise StateKVError("state_cannot_mix_default_and_grouped_pages")
            for block_id in new_ids:
                self._require_resident_block(block_id)
            # State ownership is lossless: pages must cover the complete
            # prompt prefix in order.  A final partial page may be retained
            # for publication, but attach exposes only complete pages.
            required_pages = (int(logical_length) + self.cache.block_size - 1) // self.cache.block_size
            if new_ids and len(new_ids) < required_pages:
                raise StateKVError("state_manifest_missing_pages")
            if new_group_ids:
                group_pages = min(len(ids) for ids in new_group_ids.values())
                if group_pages < required_pages:
                    raise StateKVError("group_state_manifest_missing_pages")

            old_ids = set(entry.block_ids)
            new_id_set = set(new_ids)
            for block_id in new_id_set - old_ids:
                self.cache._retain_state_block(self._block(block_id))
            for block_id in old_ids - new_id_set:
                self.cache._release_state_block(self._block(block_id))

            old_group_ids = self._entry_group_physical_ids(entry)
            new_group_physical_ids = self._group_physical_ids(new_group_ids, group_partition)
            for key, block in new_group_physical_ids.items():
                if key not in old_group_ids:
                    self.cache._retain_state_block(block)
            for key, block in old_group_ids.items():
                if key not in new_group_physical_ids:
                    self.cache._release_state_block(block)

            entry.block_ids = new_ids
            entry.logical_length = int(logical_length)
            supplied_hashes = tuple(self._hash_text(value) for value in block_hashes or ())
            entry.block_hashes = tuple(
                supplied_hashes[index] if index < len(supplied_hashes) else ""
                for index in range(len(new_ids))
            )
            entry.block_ids_by_group = new_group_ids
            entry.group_partition = group_partition if new_group_ids else None
            entry.block_hashes_by_group = {
                name: tuple(
                    self._hash_text(value)
                    for value in (block_hashes_by_group or {}).get(name, ())
                )
                for name in new_group_ids
            }
            entry.logical_token_digest = self._digest(token_ids)
            entry.generation += 1
            entry.status = "resident" if (new_ids or new_group_ids) else "open"
            entry.owner_ref_count = len(new_ids) + sum(len(ids) for ids in new_group_ids.values())
            entry.last_access_ns = time.monotonic_ns()
            self._emit("state_resident", entry)
            return entry.snapshot()

    def park_state(self, state_id: str) -> dict:
        """Mark a published state inactive without releasing its owner refs."""
        self._require_enabled()
        with self._lock:
            entry = self._states.get(state_id)
            if entry is None:
                raise StateKVError("state_missing")
            if entry.status not in {"released", "evicted", "partial"}:
                entry.status = "parked" if entry.block_ids or entry.block_ids_by_group else "open"
            entry.last_access_ns = time.monotonic_ns()
            self._emit("state_parked", entry)
            return entry.snapshot()

    def evict_state(self, state_id: str, *, reason: str = "pressure") -> dict:
        """Drop state owner refs and make the state a safe miss."""
        self._require_enabled()
        with self._lock:
            entry = self._states.get(state_id)
            if entry is None:
                return {"state_id": state_id, "status": "missing"}
            return self._evict_entry_locked(entry, reason=reason)

    def debug_drop_page(self, state_id: str, page_index: int) -> dict:
        """Release one physical page while retaining the state manifest.

        This internal replay hook models a page disappearing from the
        allocator before its event reaches Gateway.  The next attach performs
        the normal contiguous scan, truncates at the missing page, emits the
        partial event and rebuilds the durable suffix.  It is intentionally
        separate from normal eviction so production lifecycle callers cannot
        request a non-contiguous state mutation.
        """
        self._require_enabled()
        try:
            page_index = int(page_index)
        except (TypeError, ValueError) as error:
            raise StateKVError("page_index must be an integer") from error
        with self._lock:
            entry = self._states.get(state_id)
            if entry is None:
                raise StateKVError("state_missing")
            if page_index < 0 or page_index >= len(entry.block_ids):
                raise StateKVError("page_index_out_of_range")
            block = self._block(entry.block_ids[page_index])
            if block is None or block.ref_cnt <= 0:
                raise StateKVError("block_missing")
            self.cache._release_state_block(block)
            # Published prompt pages also carry the ordinary prefix-index
            # reference.  Drop that reference here so the allocator observes
            # a genuinely absent physical page rather than a still-resident
            # page whose state owner was merely detached.
            if block.ref_cnt > 0:
                self.cache.release(block)
            return {
                "state_id": state_id,
                "page_index": page_index,
                "status": "physical_page_dropped",
                "snapshot": entry.snapshot(),
            }

    def reclaim_for_allocation(self, required_blocks: int) -> dict:
        """Evict inactive state pages when the allocator needs capacity.

        State owner references intentionally keep pages out of the normal free
        queue.  Under pressure, however, a parked state must be a reclaimable
        cache victim; otherwise a long-lived state can make an unrelated
        request fail with an apparent OOM.  Active requests are never chosen.
        The oldest inactive state is evicted first and each eviction emits the
        normal state event consumed by Gateway's durable state mapping.
        """
        self._require_enabled()
        needed = max(0, int(required_blocks))
        if needed == 0:
            return {"required_blocks": 0, "freed_blocks": 0, "state_ids": []}
        with self._lock:
            candidates = sorted(
                (
                    entry
                    for entry in self._states.values()
                    if (entry.block_ids or entry.block_ids_by_group)
                    and not entry.request_ids
                    and entry.status in {"open", "resident", "parked"}
                ),
                key=lambda entry: (
                    0 if entry.status == "parked" else 1,
                    entry.last_access_ns,
                    entry.state_id,
                ),
            )
            freed = 0
            evicted: list[str] = []
            for entry in candidates:
                if freed >= needed:
                    break
                count = max(
                    len(entry.block_ids),
                    max((len(ids) for ids in entry.block_ids_by_group.values()), default=0),
                )
                self._evict_entry_locked(entry, reason="capacity")
                freed += count
                evicted.append(entry.state_id)
            return {
                "required_blocks": needed,
                "freed_blocks": freed,
                "state_ids": evicted,
            }

    def _evict_entry_locked(self, entry: StateKVEntry, *, reason: str) -> dict:
        """Release one entry; caller must hold ``self._lock``."""
        for block_id in entry.block_ids:
            self.cache._release_state_block(self._block(block_id))
        for block in self._entry_group_physical_ids(entry).values():
            self.cache._release_state_block(block)
        entry.block_ids = ()
        entry.block_hashes = ()
        entry.block_ids_by_group = {}
        entry.block_hashes_by_group = {}
        entry.group_partition = None
        entry.owner_ref_count = 0
        entry.status = "evicted"
        entry.generation += 1
        entry.last_access_ns = time.monotonic_ns()
        self._emit("state_evicted", entry, reason=reason)
        return entry.snapshot()

    def _truncate_to_prefix_locked(self, entry: StateKVEntry, page_count: int, *, reason: str) -> None:
        """Keep the longest resident complete prefix after page loss."""
        page_count = max(0, int(page_count))
        old_default = entry.block_ids
        for block_id in old_default[page_count:]:
            self.cache._release_state_block(self._block(block_id))
        entry.block_ids = old_default[:page_count]
        entry.block_hashes = entry.block_hashes[:page_count]
        old_group = entry.block_ids_by_group
        if old_group:
            for name, ids in old_group.items():
                for block_id in ids[page_count:]:
                    for value in self._group_physical_ids({name: (block_id,)}, entry.group_partition).values():
                        self.cache._release_state_block(value)
            entry.block_ids_by_group = {name: ids[:page_count] for name, ids in old_group.items()}
            entry.block_hashes_by_group = {
                name: hashes[:page_count]
                for name, hashes in entry.block_hashes_by_group.items()
            }
        alignment = self.cache.group_prefix_cache_alignment if old_group else self.cache.block_size
        entry.logical_length = min(entry.logical_length, page_count * alignment)
        entry.owner_ref_count = len(entry.block_ids) + sum(len(ids) for ids in entry.block_ids_by_group.values())
        entry.status = "resident" if entry.owner_ref_count else "partial"
        entry.generation += 1
        entry.last_access_ns = time.monotonic_ns()
        self._emit("state_partial", entry, reason=reason, valid_prefix_pages=page_count)

    def release_state(self, state_id: str) -> dict:
        """Explicitly close a state and release all resident page refs."""
        self._require_enabled()
        with self._lock:
            entry = self._states.get(state_id)
            if entry is None:
                return {"state_id": state_id, "status": "missing"}
            # A close request must not discard the request-to-state mapping:
            # doing so would leak request refs when the active request later
            # finishes.  The caller should detach/finish requests first.
            if entry.request_ids:
                raise StateKVError("state_has_active_requests")
            for block_id in entry.block_ids:
                self.cache._release_state_block(self._block(block_id))
            for block in self._entry_group_physical_ids(entry).values():
                self.cache._release_state_block(block)
            entry.block_ids = ()
            entry.block_hashes = ()
            entry.block_ids_by_group = {}
            entry.block_hashes_by_group = {}
            entry.group_partition = None
            entry.owner_ref_count = 0
            entry.request_ids.clear()
            entry.status = "released"
            entry.generation += 1
            entry.last_access_ns = time.monotonic_ns()
            self._emit("state_released", entry)
            return entry.snapshot()

    def snapshot(self, state_id: str | None = None) -> dict:
        """Return address-free state metadata for diagnostics/reconciliation."""
        with self._lock:
            if state_id is not None:
                entry = self._states.get(state_id)
                return {} if entry is None else entry.snapshot()
            return {key: value.snapshot() for key, value in self._states.items()}

    def reconcile(self, snapshot: dict) -> dict:
        """Reconcile local state metadata with a remote snapshot.

        ``snapshot()`` returns ``{state_id: entry}``, while the event/snapshot
        HTTP protocol may wrap that mapping in ``{"states": ...}`` or send a
        list of state ids. Accept all three forms. A remote generation behind
        the local generation is stale and must not overwrite a newer local
        page table; both missing and fenced entries become safe partial misses.
        """
        self._require_enabled()
        if not isinstance(snapshot, dict):
            remote_states: dict[str, object] = {}
        else:
            raw_states = snapshot.get("states", snapshot)
            if isinstance(raw_states, dict):
                remote_states = raw_states
            elif isinstance(raw_states, (list, tuple, set)):
                remote_states = {str(state_id): {} for state_id in raw_states}
            else:
                remote_states = {}
        changed = []
        with self._lock:
            for state_id, entry in self._states.items():
                if entry.status not in {"resident", "parked"}:
                    continue
                remote = remote_states.get(state_id)
                reason = None
                if remote is None:
                    reason = "snapshot_missing"
                elif isinstance(remote, dict):
                    if remote.get("runtime_epoch") not in (None, self.cache.runtime_epoch):
                        reason = "runtime_epoch_mismatch"
                    elif remote.get("status") in {"evicted", "released", "partial"}:
                        reason = str(remote["status"])
                    else:
                        try:
                            remote_epoch = (
                                int(remote["state_epoch"])
                                if remote.get("state_epoch") is not None
                                else None
                            )
                            remote_generation = (
                                int(remote["generation"])
                                if remote.get("generation") is not None
                                else None
                            )
                        except (TypeError, ValueError):
                            reason = "invalid_snapshot_fence"
                        if reason is None and remote_epoch is not None and remote_epoch != entry.state_epoch:
                            reason = "state_epoch_mismatch"
                        if reason is None and remote_generation is not None and remote_generation < entry.generation:
                            reason = "stale_generation"
                if reason is not None:
                    # A fenced or missing remote entry is a safe miss.  Drop
                    # the local owner refs as part of the transition so an
                    # old runtime cannot keep physical pages pinned after a
                    # restart/reconcile.  A stale-generation event is the
                    # exception: it must not destroy a newer local page
                    # table, so retain the mapping and only report it.
                    if reason != "stale_generation":
                        self._truncate_to_prefix_locked(entry, 0, reason=reason)
                    else:
                        entry.status = "partial"
                        self._emit("state_partial", entry, reason=reason)
                    changed.append(state_id)
        return {"changed_state_ids": changed, "count": len(changed)}

    def _validate_identity(
        self,
        entry: StateKVEntry,
        *,
        state_epoch: int | None,
        generation: int | None,
    ) -> None:
        if entry.runtime_epoch != self.cache.runtime_epoch:
            # A worker restart invalidates every physical page in the old
            # runtime.  Drop owner refs before fencing the entry so stale
            # metadata cannot keep old allocator pages pinned.
            for block_id in entry.block_ids:
                self.cache._release_state_block(self._block(block_id))
            for block in self._entry_group_physical_ids(entry).values():
                self.cache._release_state_block(block)
            entry.block_ids = ()
            entry.block_hashes = ()
            entry.block_ids_by_group = {}
            entry.block_hashes_by_group = {}
            entry.group_partition = None
            entry.owner_ref_count = 0
            entry.status = "evicted"
            raise StateKVError("runtime_epoch_mismatch")
        if state_epoch is not None and int(state_epoch) != entry.state_epoch:
            raise StateKVError("state_epoch_mismatch")
        if generation is not None and int(generation) != entry.generation:
            raise StateKVError("state_generation_mismatch")

    def _block(self, block_id: int) -> "KVCacheBlock | None":
        if block_id < 0 or block_id >= len(self.cache.blocks):
            return None
        return self.cache.blocks[block_id]

    def _require_resident_block(self, block_id: int) -> "KVCacheBlock":
        block = self._block(block_id)
        if block is None or block.ref_cnt <= 0:
            raise StateKVError(f"block {block_id} is not resident")
        return block

    @staticmethod
    def _digest(token_ids: Iterable[int] | None) -> str:
        if token_ids is None:
            return ""
        payload = ",".join(str(int(token)) for token in token_ids).encode()
        return hashlib.sha256(payload).hexdigest()

    @staticmethod
    def _hash_text(value: bytes | str) -> str:
        if isinstance(value, bytes):
            return value.hex()
        return str(value)

    def _emit(self, event_type: str, entry: StateKVEntry, **extra: object) -> None:
        self.cache._emit_event(
            event_type,
            metadata={
                "state_id": entry.state_id,
                "state_epoch": entry.state_epoch,
                "generation": entry.generation,
                "status": entry.status,
                **extra,
            },
        )

    def _emit_resume_miss(self, state_id: str, request_id: str, reason: str) -> None:
        """Record a safe state attach fallback without exposing page addresses."""
        self.cache._emit_event(
            "state_resume_miss",
            metadata={
                "state_id": state_id,
                "request_id": request_id,
                "reason": str(reason),
                "hit_tokens": 0,
            },
        )
