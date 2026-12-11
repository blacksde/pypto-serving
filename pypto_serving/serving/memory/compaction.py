# Copyright (c) PyPTO Contributors.
# This program is free software; you can redistribute it and/or modify it under
# the terms of the CANN Open Software License Agreement version 2.0.

"""State KV compaction contracts shared by host metadata and NPU adapters.

The allocator owns physical pages while the model runtime owns the device
copy.  Keeping the plan and the commit protocol here prevents a partially
copied state from becoming visible to the scheduler.  An adapter may be
implemented by an Ascend runner, or replaced by a deterministic fake in unit
tests; both use the same logical-position contract.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence


class CompactionError(RuntimeError):
    """Raised when a compaction plan or device copy is invalid."""


@dataclass(frozen=True, slots=True)
class ContiguousCompactionPlan:
    """A page-aligned copy plan with an address-free logical position map."""

    state_id: str
    source_generation: int
    page_size: int
    logical_length: int
    retained_positions: tuple[int, ...]
    source_block_ids: tuple[int, ...]
    destination_block_ids: tuple[int, ...]

    @property
    def retained_length(self) -> int:
        return len(self.retained_positions)

    @property
    def logical_position_map(self) -> tuple[int, ...]:
        """Map each compact physical token slot to its original position."""
        return self.retained_positions

    @property
    def page_count(self) -> int:
        return len(self.destination_block_ids)

    def as_dict(self) -> dict:
        return {
            "state_id": self.state_id,
            "source_generation": self.source_generation,
            "page_size": self.page_size,
            "logical_length": self.logical_length,
            "retained_positions": list(self.retained_positions),
            "logical_position_map": list(self.logical_position_map),
            "source_block_ids": list(self.source_block_ids),
            "destination_block_ids": list(self.destination_block_ids),
            "page_count": self.page_count,
        }


class StateCompactionAdapter(Protocol):
    """Device-side implementation of page copy and logical-position binding."""

    def copy_contiguous(self, plan: ContiguousCompactionPlan) -> None:
        """Copy K/V pages and publish the logical position map on device.

        The method must raise before returning if either K or V copy fails.
        The state manager commits the new page table only after this returns.
        """


def build_contiguous_plan(
    *,
    state_id: str,
    generation: int,
    logical_length: int,
    retained_positions: Sequence[int],
    source_block_ids: Sequence[int],
    destination_block_ids: Sequence[int],
    page_size: int,
) -> ContiguousCompactionPlan:
    """Validate and construct a page-aligned compaction plan.

    A physical page may only be copied when every token in it is retained.
    This conservative rule keeps the first Ascend adapter correct and leaves
    sub-page sparse selection for a later kernel revision.  ``retained_positions``
    therefore contains all retained token positions, grouped into complete
    page-sized contiguous runs (for example ``0..127, 256..383``).
    """
    page_size = int(page_size)
    logical_length = int(logical_length)
    if page_size <= 0 or logical_length < 0:
        raise CompactionError("invalid page_size or logical_length")
    positions = tuple(int(position) for position in retained_positions)
    if any(position < 0 or position >= logical_length for position in positions):
        raise CompactionError("retained position is outside logical length")
    if tuple(sorted(set(positions))) != positions:
        raise CompactionError("retained positions must be sorted and unique")
    if len(positions) % page_size:
        raise CompactionError("retained positions must contain complete pages")
    for offset in range(0, len(positions), page_size):
        page = positions[offset : offset + page_size]
        if page[0] % page_size != 0 or page != tuple(range(page[0], page[0] + page_size)):
            raise CompactionError("retained positions must contain contiguous aligned pages")
    expected_pages = len(positions) // page_size
    source = tuple(int(block_id) for block_id in source_block_ids)
    destination = tuple(int(block_id) for block_id in destination_block_ids)
    source_page_indexes = tuple(positions[offset] // page_size for offset in range(0, len(positions), page_size))
    if source_page_indexes and max(source_page_indexes) >= len(source):
        raise CompactionError("source pages do not cover retained positions")
    if len(destination) != expected_pages:
        raise CompactionError("destination page count does not match retained positions")
    if len(set(destination)) != len(destination):
        raise CompactionError("destination pages contain duplicates")
    return ContiguousCompactionPlan(
        state_id=state_id,
        source_generation=int(generation),
        page_size=page_size,
        logical_length=logical_length,
        retained_positions=positions,
        source_block_ids=tuple(source[index] for index in source_page_indexes),
        destination_block_ids=destination,
    )

