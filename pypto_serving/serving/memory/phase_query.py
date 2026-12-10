# Copyright (c) PyPTO Contributors.
# This module is metadata-only; it never stores hidden states or device KV.

"""Bounded phase/query metadata for state-aware KV retention.

AgentKV's query representatives are used to choose logical token positions,
while the state owner remains the source of truth for physical page lifetime.
The ring therefore stores only positions, phase labels and optional scalar
scores.  The implementation is deterministic and can be used before an NPU
compact kernel is available; callers can still fall back to a contiguous
history prefill when a sparse layout is unsupported.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Iterable, Mapping


DEFAULT_PHASES = ("system", "user", "think", "act", "tool", "other")


@dataclass(frozen=True, slots=True)
class PhaseSpan:
    phase: str
    start: int
    end: int

    def __post_init__(self) -> None:
        if not self.phase:
            raise ValueError("phase must be non-empty")
        if self.start < 0 or self.end < self.start:
            raise ValueError("phase span must satisfy 0 <= start <= end")

    @property
    def length(self) -> int:
        return self.end - self.start


@dataclass(frozen=True, slots=True)
class QuerySample:
    phase: str
    logical_position: int
    score: float | None = None
    step: int = 0
    sequence: int = 0

    def __post_init__(self) -> None:
        if not self.phase:
            raise ValueError("phase must be non-empty")
        if self.logical_position < 0:
            raise ValueError("logical_position must be non-negative")


class PhaseQueryRing:
    """A fixed-size, per-phase query representative ring.

    Each phase has at most ``per_phase_capacity`` samples and the whole state
    has at most ``total_capacity``.  A duplicate logical position replaces its
    older score.  Eviction is oldest-first by insertion sequence, so a replay
    produces the same representatives independent of dictionary iteration.
    """

    def __init__(
        self,
        *,
        phases: Iterable[str] = DEFAULT_PHASES,
        per_phase_capacity: int = 8,
        total_capacity: int = 32,
    ) -> None:
        if per_phase_capacity <= 0 or total_capacity <= 0:
            raise ValueError("query ring capacities must be positive")
        phase_names = tuple(dict.fromkeys(str(phase) for phase in phases if str(phase)))
        if not phase_names:
            raise ValueError("at least one phase is required")
        if total_capacity < per_phase_capacity:
            raise ValueError("total_capacity must be >= per_phase_capacity")
        self.phases = phase_names
        self.per_phase_capacity = int(per_phase_capacity)
        self.total_capacity = int(total_capacity)
        self._samples: dict[str, deque[QuerySample]] = {
            phase: deque(maxlen=self.per_phase_capacity) for phase in phase_names
        }
        self._sequence = 0

    def record(
        self,
        phase: str,
        logical_position: int,
        *,
        score: float | None = None,
        step: int = 0,
    ) -> QuerySample:
        phase = str(phase)
        if phase not in self._samples:
            # Unknown phases are valid (for a new template) but still obey the
            # same per-phase cap and are included in snapshots.
            self._samples[phase] = deque(maxlen=self.per_phase_capacity)
        position = int(logical_position)
        if position < 0:
            raise ValueError("logical_position must be non-negative")
        self._sequence += 1
        sample = QuerySample(phase, position, None if score is None else float(score), int(step), self._sequence)
        bucket = self._samples[phase]
        bucket = deque(
            (item for item in bucket if item.logical_position != position),
            maxlen=self.per_phase_capacity,
        )
        bucket.append(sample)
        self._samples[phase] = bucket
        self._trim_total()
        return sample

    def _trim_total(self) -> None:
        while len(self) > self.total_capacity:
            oldest_phase, oldest = min(
                (
                    (phase, item)
                    for phase, bucket in self._samples.items()
                    for item in bucket
                ),
                key=lambda pair: pair[1].sequence,
            )
            bucket = self._samples[oldest_phase]
            bucket.remove(oldest)

    def __len__(self) -> int:
        return sum(len(bucket) for bucket in self._samples.values())

    def freeze(self) -> tuple[QuerySample, ...]:
        return tuple(
            sorted(
                (item for bucket in self._samples.values() for item in bucket),
                key=lambda item: (item.logical_position, item.sequence),
            )
        )

    def positions(self) -> tuple[int, ...]:
        return tuple(dict.fromkeys(item.logical_position for item in self.freeze()))

    def snapshot(self) -> dict[str, list[dict[str, int | float | None]]]:
        return {
            phase: [
                {
                    "logical_position": item.logical_position,
                    "score": item.score,
                    "step": item.step,
                }
                for item in sorted(bucket, key=lambda value: value.sequence)
            ]
            for phase, bucket in sorted(self._samples.items())
            if bucket
        }


def normalize_phase_spans(raw: Iterable[PhaseSpan | Mapping[str, object]] | None) -> tuple[PhaseSpan, ...]:
    """Validate JSON-compatible phase spans at the state boundary."""
    if raw is None:
        return ()
    spans: list[PhaseSpan] = []
    for value in raw:
        if isinstance(value, PhaseSpan):
            spans.append(value)
            continue
        if not isinstance(value, Mapping):
            raise ValueError("phase span must be an object")
        spans.append(
            PhaseSpan(
                str(value.get("phase", "other")),
                int(value["start"]),
                int(value["end"]),
            )
        )
    return tuple(spans)


def page_aligned_budget(budget_tokens: int, *, page_size: int = 128) -> int:
    if budget_tokens <= 0 or page_size <= 0:
        raise ValueError("budget_tokens and page_size must be positive")
    return ((int(budget_tokens) + page_size - 1) // page_size) * page_size


def select_retained_positions(
    logical_length: int,
    budget_tokens: int | None,
    *,
    policy: str = "identity",
    ring: PhaseQueryRing | None = None,
    phase_spans: Iterable[PhaseSpan] = (),
    candidate_scores: Mapping[int, float] | None = None,
    page_size: int = 128,
) -> tuple[int, ...]:
    """Select logical positions for a state retention plan.

    ``identity`` preserves every position and rejects an undersized budget;
    this prevents a caller from silently changing model semantics. ``recent``
    keeps the newest page-aligned window. ``agentkv-stageq`` starts with query
    representatives and phase boundaries, ranks supplied scores when present,
    and fills the remaining budget from the recent tail. The returned positions
    are always sorted in logical order.
    """
    length = int(logical_length)
    if length < 0:
        raise ValueError("logical_length must be non-negative")
    if budget_tokens is None:
        budget = length
    else:
        budget = min(length, page_aligned_budget(int(budget_tokens), page_size=page_size))
    policy = str(policy or "identity").lower()
    if policy in {"identity", "none"}:
        if budget < length:
            raise ValueError("identity policy cannot truncate logical history")
        return tuple(range(length))
    if budget == 0:
        return ()
    if policy == "recent":
        return tuple(range(max(0, length - budget), length))
    if policy not in {"agentkv", "agentkv-stageq", "stageq"}:
        raise ValueError(f"unknown state KV policy: {policy}")

    selected: set[int] = set()
    if ring is not None:
        selected.update(position for position in ring.positions() if position < length)
    for span in phase_spans:
        if span.start < length:
            selected.add(span.start)
        if span.end > 0:
            selected.add(min(length - 1, span.end - 1))
    selected = {position for position in selected if 0 <= position < length}
    if candidate_scores:
        ranked = sorted(
            selected,
            key=lambda position: (float(candidate_scores.get(position, float("-inf"))), position),
            reverse=True,
        )
        selected = set(ranked[:budget])
    if len(selected) < budget:
        selected.update(range(max(0, length - budget), length))
    if len(selected) > budget:
        ranked = sorted(
            selected,
            key=lambda position: (
                float(candidate_scores.get(position, float("-inf"))) if candidate_scores else 0.0,
                position,
            ),
            reverse=True,
        )
        selected = set(ranked[:budget])
    return tuple(sorted(selected))

