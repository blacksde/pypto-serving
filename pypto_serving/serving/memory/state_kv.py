# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. PyPTO Serving is distributed without any warranty.

"""State-owned KV lifetime management.

The prefix cache is an address-free, best-effort index.  This module adds the
second ownership domain required by Stateful API serving: a state keeps a
reference to its resident pages after the request reference is released.  The
implementation deliberately only manages metadata and page ownership.  NPU
compaction and sparse attention are runtime adapters that will be added after
this lifecycle is stable.
"""

from __future__ import annotations

import hashlib
import threading
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Iterable

from .phase_query import (
    PhaseQueryRing,
    PhaseSpan,
    normalize_phase_spans,
    select_retained_positions,
)
from .compaction import (
    CompactionError,
    ContiguousCompactionPlan,
    StateCompactionAdapter,
    build_contiguous_plan,
)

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
    retained_positions: tuple[int, ...]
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
    retained_positions: tuple[int, ...] = ()
    block_ids: tuple[int, ...] = ()
    block_hashes: tuple[str, ...] = ()
    # Grouped/MTP/EAGLE caches use local IDs within one stable partition.
    # The mapping is committed atomically with the default page set.
    block_ids_by_group: dict[str, tuple[int, ...]] = field(default_factory=dict)
    block_hashes_by_group: dict[str, tuple[str, ...]] = field(default_factory=dict)
    group_partition: int | None = None
    logical_position_map: tuple[int, ...] = ()
    status: str = "open"
    policy: str = "identity"
    kv_budget_tokens: int | None = None
    owner_ref_count: int = 0
    last_access_ns: int = field(default_factory=time.monotonic_ns)
    phase_spans: tuple[PhaseSpan, ...] = ()
    query_ring: PhaseQueryRing = field(default_factory=PhaseQueryRing, repr=False)
    request_ids: set[str] = field(default_factory=set, repr=False)

    @property
    def retained_length(self) -> int:
        return len(self.retained_positions) if self.retained_positions else len(self.block_ids)

    @property
    def resident(self) -> bool:
        return self.status in {"open", "resident", "parked", "compacting"} and bool(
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
            "retained_positions": list(self.retained_positions),
            "block_ids": list(self.block_ids),
            "block_hashes": list(self.block_hashes),
            "block_ids_by_group": {
                name: list(block_ids) for name, block_ids in self.block_ids_by_group.items()
            },
            "block_hashes_by_group": {
                name: list(block_hashes) for name, block_hashes in self.block_hashes_by_group.items()
            },
            "group_partition": self.group_partition,
            "logical_position_map": list(self.logical_position_map),
            "status": self.status,
            "policy": self.policy,
            "kv_budget_tokens": self.kv_budget_tokens,
            "owner_ref_count": self.owner_ref_count,
            "retained_length": self.retained_length,
            "resident": self.resident,
            "last_access_ns": self.last_access_ns,
            "phase_spans": [
                {"phase": span.phase, "start": span.start, "end": span.end}
                for span in self.phase_spans
            ],
            "query_ring": self.query_ring.snapshot(),
        }


class StateKVManager:
    """Own state-to-page mappings independently of request references.

    A state operation is serialized under one lock.  Page ref-count changes
    are delegated to :class:`KvCacheManager`, so the existing allocator keeps
    its single free-queue invariant.  The manager currently supports a
    default and grouped page sets. Device compaction is transactional: an
    adapter copies K/V pages and binds logical positions before the page table
    is committed.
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

    def open_state(
        self,
        state_id: str,
        *,
        state_epoch: int = 0,
        generation: int | None = None,
        policy: str = "identity",
        kv_budget_tokens: int | None = None,
        phase_spans: Iterable[PhaseSpan | dict] | None = None,
    ) -> dict:
        """Create or validate a state and return its address-free snapshot."""
        self._require_enabled()
        if not isinstance(state_id, str) or not state_id:
            raise StateKVError("state_id must be a non-empty string")
        if state_epoch < 0:
            raise StateKVError("state_epoch must be non-negative")
        if kv_budget_tokens is not None and kv_budget_tokens <= 0:
            raise StateKVError("kv_budget_tokens must be positive")
        with self._lock:
            entry = self._states.get(state_id)
            if entry is None:
                entry = StateKVEntry(
                    state_id=state_id,
                    state_epoch=int(state_epoch),
                    runtime_epoch=self.cache.runtime_epoch,
                    cache_namespace=self.cache.cache_namespace,
                    policy=policy,
                    kv_budget_tokens=kv_budget_tokens,
                    phase_spans=normalize_phase_spans(phase_spans),
                )
                self._states[state_id] = entry
                self._emit("state_opened", entry)
            else:
                self._validate_identity(entry, state_epoch=state_epoch, generation=generation)
                if policy:
                    entry.policy = policy
                if kv_budget_tokens is not None:
                    entry.kv_budget_tokens = kv_budget_tokens
                if phase_spans is not None:
                    entry.phase_spans = normalize_phase_spans(phase_spans)
                entry.last_access_ns = time.monotonic_ns()
            return entry.snapshot()

    def record_phase_spans(
        self,
        state_id: str,
        spans: Iterable[PhaseSpan | dict],
        *,
        state_epoch: int | None = None,
        generation: int | None = None,
    ) -> dict:
        """Attach validated logical phase boundaries to a state."""
        self._require_enabled()
        with self._lock:
            entry = self._states.get(state_id)
            if entry is None:
                raise StateKVError("state_missing")
            self._validate_identity(entry, state_epoch=state_epoch, generation=generation)
            entry.phase_spans = normalize_phase_spans(spans)
            entry.last_access_ns = time.monotonic_ns()
            return entry.snapshot()

    def record_query(
        self,
        state_id: str,
        phase: str,
        logical_position: int,
        *,
        score: float | None = None,
        step: int = 0,
        state_epoch: int | None = None,
        generation: int | None = None,
    ) -> dict:
        """Record one bounded Stage-Q representative for a state."""
        self._require_enabled()
        with self._lock:
            entry = self._states.get(state_id)
            if entry is None:
                raise StateKVError("state_missing")
            self._validate_identity(entry, state_epoch=state_epoch, generation=generation)
            entry.query_ring.record(phase, logical_position, score=score, step=step)
            entry.last_access_ns = time.monotonic_ns()
            return entry.snapshot()

    def retention_plan(
        self,
        state_id: str,
        *,
        logical_length: int | None = None,
        candidate_scores: dict[int, float] | None = None,
    ) -> tuple[int, ...]:
        """Return logical positions selected by the state's configured policy."""
        self._require_enabled()
        with self._lock:
            entry = self._states.get(state_id)
            if entry is None:
                raise StateKVError("state_missing")
            length = entry.logical_length if logical_length is None else int(logical_length)
            return select_retained_positions(
                length,
                entry.kv_budget_tokens,
                policy=entry.policy,
                ring=entry.query_ring,
                phase_spans=entry.phase_spans,
                candidate_scores=candidate_scores,
                page_size=self.cache.block_size,
            )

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
                return {"accepted": False, "reason": "state_missing", "hit_tokens": 0}
            self._validate_identity(entry, state_epoch=state_epoch, generation=generation)
            if entry.status in {"evicted", "released", "partial"}:
                return {"accepted": False, "reason": entry.status, "hit_tokens": 0}
            if not entry.block_ids and not entry.block_ids_by_group:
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
            usable_block_count = min(len(entry.block_ids), self._default_full_page_count(entry))
            if usable_block_count <= 0:
                return {"accepted": False, "reason": "state_no_full_page", "hit_tokens": 0}
            usable_block_ids = entry.block_ids[:usable_block_count]
            blocks: list[KVCacheBlock] = []
            supplied_hashes = tuple(self._hash_text(value) for value in block_hashes or ())
            if entry.block_hashes:
                for index, expected in enumerate(entry.block_hashes):
                    if not expected:
                        continue
                    if index >= len(supplied_hashes) or supplied_hashes[index] != expected:
                        return {
                            "accepted": False,
                            "reason": "prompt_proof_mismatch",
                            "hit_tokens": 0,
                        }
            for block_id in usable_block_ids:
                block = self._block(block_id)
                if block is None or block.ref_cnt <= 0:
                    for pinned in blocks:
                        self.cache.release(pinned)
                    self._mark_partial_locked(entry, reason="block_missing")
                    return {"accepted": False, "reason": "block_missing", "hit_tokens": 0}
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
                "retained_positions": list(entry.retained_positions),
                "logical_position_map": self._request_logical_position_map(entry),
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

    @staticmethod
    def _request_logical_position_map(entry: StateKVEntry) -> list[int]:
        """Return only non-identity maps on the request fast path."""
        positions = entry.logical_position_map or entry.retained_positions
        if positions == tuple(range(entry.logical_length)):
            return []
        return list(positions)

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
            return {"accepted": False, "reason": "group_partition_mismatch", "hit_tokens": 0}
        supplied = {
            name: tuple(self._hash_text(value) for value in values)
            for name, values in (block_hashes_by_group or {}).items()
        }
        for name, expected_values in entry.block_hashes_by_group.items():
            actual = supplied.get(name, ())
            if any(expected and (index >= len(actual) or actual[index] != expected)
                   for index, expected in enumerate(expected_values)):
                return {"accepted": False, "reason": "prompt_proof_mismatch", "hit_tokens": 0}
        physical = self._entry_group_physical_ids(entry)
        if not physical or any(block.ref_cnt <= 0 for block in physical.values()):
            self._mark_partial_locked(entry, reason="group_block_missing")
            return {"accepted": False, "reason": "group_block_missing", "hit_tokens": 0}
        alignment = self.cache.group_prefix_cache_alignment
        page_count = min(len(ids) for ids in entry.block_ids_by_group.values())
        hit_tokens = min(page_count * alignment, (entry.logical_length // alignment) * alignment)
        self.cache.adopt_group_request(
            request_id,
            entry.block_ids_by_group,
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
                name: list(ids) for name, ids in entry.block_ids_by_group.items()
            },
            "group_partition": entry.group_partition,
            "hit_tokens": hit_tokens,
            "logical_length": entry.logical_length,
            "retained_positions": list(entry.retained_positions),
            "logical_position_map": self._request_logical_position_map(entry),
        }

    def publish_turn(
        self,
        state_id: str,
        block_ids: Iterable[int],
        *,
        logical_length: int,
        token_ids: Iterable[int] | None = None,
        retained_positions: Iterable[int] | None = None,
        block_hashes: Iterable[bytes | str] | None = None,
        state_epoch: int | None = None,
        generation: int | None = None,
        policy: str | None = None,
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
            if retained_positions is None:
                positions = select_retained_positions(
                    logical_length,
                    entry.kv_budget_tokens,
                    policy=entry.policy,
                    ring=entry.query_ring,
                    phase_spans=entry.phase_spans,
                    page_size=self.cache.block_size,
                )
            else:
                positions = tuple(int(position) for position in retained_positions)
            if positions and any(position < 0 or position >= logical_length for position in positions):
                raise StateKVError("retained_positions must be within logical_length")
            if (
                entry.kv_budget_tokens is not None
                and positions
                and len(positions) > entry.kv_budget_tokens
            ):
                raise StateKVError("retained_positions exceed kv_budget_tokens")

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
            entry.retained_positions = positions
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
            entry.logical_position_map = positions
            entry.generation += 1
            entry.status = "resident" if (new_ids or new_group_ids) else "open"
            entry.owner_ref_count = len(new_ids) + sum(len(ids) for ids in new_group_ids.values())
            entry.last_access_ns = time.monotonic_ns()
            if policy:
                entry.policy = policy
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

    def compact_state(
        self,
        state_id: str,
        adapter: StateCompactionAdapter,
        *,
        retained_positions: Iterable[int] | None = None,
        state_epoch: int | None = None,
        generation: int | None = None,
    ) -> dict:
        """Copy retained complete pages and atomically publish a new page table.

        Allocation references are temporary until the adapter reports a
        successful device copy.  A failed copy releases those references and
        leaves the source generation untouched, which is the required safe
        fallback for runtimes without sparse logical-position attention.
        """
        self._require_enabled()
        with self._lock:
            entry = self._states.get(state_id)
            if entry is None:
                raise StateKVError("state_missing")
            self._validate_identity(entry, state_epoch=state_epoch, generation=generation)
            if entry.block_ids_by_group:
                raise StateKVError("grouped_compaction_not_supported")
            if entry.request_ids:
                raise StateKVError("state_has_active_requests")
            if not entry.block_ids:
                raise StateKVError("state_empty")
            positions = tuple(
                entry.retained_positions if retained_positions is None
                else (int(position) for position in retained_positions)
            )
            destination = []
            committed = False
            failure_emitted = False
            try:
                source_ids = tuple(entry.block_ids)
                entry.status = "compacting"
                page_count = len(positions) // self.cache.block_size
                allocated = self.cache.allocate_blocks(page_count)
                destination = [] if allocated is None else allocated
                if allocated is None:
                    raise CompactionError("insufficient_destination_pages")
                plan = build_contiguous_plan(
                    state_id=entry.state_id,
                    generation=entry.generation,
                    logical_length=entry.logical_length,
                    retained_positions=positions,
                    source_block_ids=source_ids,
                    destination_block_ids=tuple(block.block_id for block in destination),
                    page_size=self.cache.block_size,
                )
                self._emit("state_compaction_started", entry, plan=plan.as_dict())
                try:
                    adapter.copy_contiguous(plan)
                except Exception as error:  # noqa: BLE001 - adapter is a device boundary
                    for block in destination:
                        self.cache.release(block)
                    entry.status = "resident"
                    self._emit(
                        "state_compaction_failed", entry,
                        reason=type(error).__name__,
                    )
                    failure_emitted = True
                    raise CompactionError("device_copy_failed") from error

                # Commit new ownership before dropping the old generation.
                for block in destination:
                    self.cache._retain_state_block(block)
                    self.cache.release(block)  # transfer temporary request ref
                for block_id in source_ids:
                    self.cache._release_state_block(self._block(block_id))
                source_hashes = entry.block_hashes
                entry.block_ids = tuple(block.block_id for block in destination)
                entry.block_hashes = tuple(
                    source_hashes[position // self.cache.block_size]
                    if position // self.cache.block_size < len(source_hashes) else ""
                    for position in positions[:: self.cache.block_size]
                )
                entry.retained_positions = positions
                entry.logical_position_map = positions
                entry.owner_ref_count = len(destination)
                entry.generation += 1
                entry.status = "resident"
                entry.last_access_ns = time.monotonic_ns()
                committed = True
                self._emit(
                    "state_compacted", entry,
                    source_generation=plan.source_generation,
                    plan=plan.as_dict(),
                )
                return entry.snapshot()
            except Exception:
                if not committed and destination:
                    for block in destination:
                        if block.ref_cnt > 0 and block.state_ref_cnt == 0:
                            self.cache.release(block)
                if not committed and not failure_emitted:
                    self._emit(
                        "state_compaction_failed", entry,
                        reason="plan_or_allocation_error",
                    )
                if entry.status == "compacting":
                    entry.status = "resident"
                raise

    def evict_state(self, state_id: str, *, reason: str = "pressure") -> dict:
        """Drop state owner refs and make the state a safe miss."""
        self._require_enabled()
        with self._lock:
            entry = self._states.get(state_id)
            if entry is None:
                return {"state_id": state_id, "status": "missing"}
            return self._evict_entry_locked(entry, reason=reason)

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
        entry.retained_positions = ()
        entry.logical_position_map = ()
        entry.owner_ref_count = 0
        entry.status = "evicted"
        entry.generation += 1
        entry.last_access_ns = time.monotonic_ns()
        self._emit("state_evicted", entry, reason=reason)
        return entry.snapshot()

    def _mark_partial_locked(self, entry: StateKVEntry, *, reason: str) -> None:
        """Drop all state ownership after a partial physical page loss."""
        for block_id in entry.block_ids:
            self.cache._release_state_block(self._block(block_id))
        for block in self._entry_group_physical_ids(entry).values():
            self.cache._release_state_block(block)
        entry.block_ids = ()
        entry.block_hashes = ()
        entry.block_ids_by_group = {}
        entry.block_hashes_by_group = {}
        entry.group_partition = None
        entry.retained_positions = ()
        entry.logical_position_map = ()
        entry.owner_ref_count = 0
        entry.status = "partial"
        entry.generation += 1
        entry.last_access_ns = time.monotonic_ns()
        self._emit("state_partial", entry, reason=reason)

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
            entry.retained_positions = ()
            entry.logical_position_map = ()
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
                if entry.status not in {"resident", "parked", "compacting"}:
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
                    entry.status = "partial"
                    changed.append(state_id)
                    self._emit("state_partial", entry, reason=reason)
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
            entry.retained_positions = ()
            entry.logical_position_map = ()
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
