import pytest

from pypto_serving.serving.memory.phase_query import (
    PhaseQueryRing,
    PhaseSpan,
    normalize_phase_spans,
    page_aligned_budget,
    select_retained_positions,
)


def test_phase_query_ring_is_bounded_and_replaces_duplicate_positions():
    ring = PhaseQueryRing(per_phase_capacity=2, total_capacity=3)
    ring.record("think", 10, score=1.0, step=1)
    ring.record("think", 10, score=3.0, step=2)
    ring.record("tool", 20, score=2.0, step=3)
    ring.record("user", 30, score=4.0, step=4)
    ring.record("act", 40, score=5.0, step=5)

    assert len(ring) == 3
    assert ring.positions() == (20, 30, 40)
    assert "think" not in ring.snapshot()


def test_phase_query_ring_keeps_per_phase_capacity_and_freezes_sorted():
    ring = PhaseQueryRing(per_phase_capacity=2, total_capacity=8)
    ring.record("tool", 8, step=8)
    ring.record("tool", 2, step=2)
    ring.record("tool", 5, step=5)

    assert ring.positions() == (2, 5)
    assert [item.logical_position for item in ring.freeze()] == [2, 5]


def test_agentkv_stageq_selects_representatives_and_recent_tail():
    ring = PhaseQueryRing()
    ring.record("tool", 4, score=10.0)
    ring.record("think", 18, score=1.0)
    spans = normalize_phase_spans([{"phase": "system", "start": 0, "end": 4}])

    positions = select_retained_positions(
        40,
        16,
        policy="agentkv-stageq",
        ring=ring,
        phase_spans=spans,
        candidate_scores={4: 10.0, 18: 1.0, 0: 0.5},
        page_size=1,
    )
    assert len(positions) == 16
    assert positions == tuple(sorted(positions))
    assert 4 in positions
    assert positions[-1] == 39


def test_identity_rejects_silent_truncation_and_recent_aligns_budget():
    with pytest.raises(ValueError, match="cannot truncate"):
        select_retained_positions(300, 129, policy="identity")
    assert page_aligned_budget(129) == 256
    assert select_retained_positions(300, 129, policy="recent") == tuple(range(44, 300))


def test_phase_span_validation():
    assert normalize_phase_spans([{"phase": "user", "start": 1, "end": 3}]) == (
        PhaseSpan("user", 1, 3),
    )
    with pytest.raises(ValueError):
        normalize_phase_spans([{"phase": "user", "start": 3, "end": 1}])

