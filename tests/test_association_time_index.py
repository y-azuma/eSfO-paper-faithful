from __future__ import annotations

import struct

import numpy as np
import pytest

from esfo import tracks
from esfo.tracks import AssociationResult, EventCluster


def _cluster(cluster_id: int, points_txy) -> EventCluster:
    points = np.asarray(points_txy, dtype=np.float64)
    indices = np.arange(len(points), dtype=np.int64) + 1000 * cluster_id
    return EventCluster(cluster_id, indices, indices, points)


def _edge_bytes(result: AssociationResult) -> tuple[tuple[int, int, bytes], ...]:
    return tuple((edge.source_cluster_id, edge.target_cluster_id,
                  struct.pack("=d", edge.distance)) for edge in result.edges)


def _assert_exact(actual: AssociationResult, expected: AssociationResult) -> None:
    assert _edge_bytes(actual) == _edge_bytes(expected)
    assert actual.components == expected.components
    assert actual.diagnostics == expected.diagnostics
    for left, right in zip(actual.tracks, expected.tracks, strict=True):
        assert (left.track_id, left.cluster_ids) == (right.track_id, right.cluster_ids)
        for name in ("event_indices", "source_indices", "points_txy"):
            a, b = getattr(left, name), getattr(right, name)
            assert (a.dtype, a.shape, a.tobytes()) == (b.dtype, b.shape, b.tobytes())


def _literal_edges(clusters, n_sigma, phi):
    """Independent literal statement of the frozen directed selection rule."""
    descriptors = {c.cluster_id: c.descriptor(n_sigma) for c in clusters}
    selected = []
    for source in sorted(descriptors):
        tail = descriptors[source][1]
        viable = []
        for target in sorted(descriptors):
            head = descriptors[target][0]
            if source == target or float(head[0]) < float(tail[0]):
                continue
            cost = float(np.linalg.norm(head - tail))
            if cost < phi:
                viable.append((cost, float(head[0]), target))
        if viable:
            cost, _, target = min(viable)
            selected.append((source, target, struct.pack("=d", cost)))
    return tuple(selected)


@pytest.mark.parametrize("seed", (17, 123, 4801))
@pytest.mark.parametrize(("n_sigma", "phi"), ((1, 0.75), (5, 30.0), (9, 125.0)))
def test_time_index_matches_literal_and_exhaustive_random_inputs(seed, n_sigma, phi):
    rng = np.random.default_rng(seed)
    clusters = []
    # Non-contiguous IDs, overlapping spans, equal timestamps and mixed lengths.
    for cid in rng.choice(np.arange(200), size=72, replace=False):
        count = int(rng.integers(1, 13))
        t = rng.integers(-85, 86) + np.sort(rng.integers(0, 15, size=count))
        xy = rng.integers(-11, 12, size=(count, 2))
        clusters.append(_cluster(int(cid), np.column_stack((t, xy))))
    original = tracks._merge_clusters_unchecked(
        clusters, n_sigma=n_sigma, phi=phi, candidate_search="exhaustive",
    )
    indexed = tracks._merge_clusters_unchecked(
        list(reversed(clusters)), n_sigma=n_sigma, phi=phi, candidate_search="time_index",
    )
    assert _edge_bytes(indexed) == _literal_edges(clusters, n_sigma, phi)
    _assert_exact(indexed, original)


@pytest.mark.parametrize("step", (-1, 0, 1))
def test_time_radius_one_ulp_boundary_remains_strict(step):
    phi = 30.0
    delta = phi if step == 0 else float(np.nextafter(phi, step * np.inf))
    clusters = [_cluster(0, [[0.0, 0.0, 0.0]]), _cluster(1, [[delta, 0.0, 0.0]])]
    indexed = tracks._merge_clusters_unchecked(clusters, n_sigma=1, phi=phi)
    original = tracks._merge_clusters_unchecked(
        clusters, n_sigma=1, phi=phi, candidate_search="exhaustive",
    )
    _assert_exact(indexed, original)
    assert [(edge.source_cluster_id, edge.target_cluster_id) for edge in indexed.edges] == (
        [(0, 1)] if step < 0 else []
    )


def test_same_time_negative_zero_and_stable_tie_resolution():
    # All three forward choices are at distance 5; earliest target then
    # smallest ID must win, even when indexed in a different order.
    tied = [
        _cluster(0, [[-4.0, 0.0, -0.0]]),
        _cluster(1, [[0.0, 3.0, 0.0]]),
        _cluster(2, [[-1.0, -4.0, 0.0]]),
        _cluster(3, [[-1.0, 4.0, 0.0]]),
        _cluster(4, [[-5.0, 0.0, 0.0]]),  # closer but backward from cluster 0
    ]
    indexed = tracks._merge_clusters_unchecked(tied[::-1], n_sigma=1, phi=6.0)
    original = tracks._merge_clusters_unchecked(
        tied, n_sigma=1, phi=6.0, candidate_search="exhaustive",
    )
    _assert_exact(indexed, original)
    assert _edge_bytes(indexed)[0] == (0, 2, struct.pack("=d", 5.0))

    same_time = [_cluster(7, [[-0.0, 2.0, 0.0]]), _cluster(8, [[0.0, 2.0, -0.0]])]
    indexed = tracks._merge_clusters_unchecked(same_time[::-1], n_sigma=1, phi=1.0)
    original = tracks._merge_clusters_unchecked(
        same_time, n_sigma=1, phi=1.0, candidate_search="exhaustive",
    )
    _assert_exact(indexed, original)
    assert [(e.source_cluster_id, e.target_cluster_id) for e in indexed.edges] == [(7, 8), (8, 7)]


def test_subnormal_radius_preserves_reference_norm_underflow():
    phi = float(np.nextafter(0.0, 1.0))
    clusters = [_cluster(0, [[0.0, 0.0, 0.0]]), _cluster(1, [[1e-170, 0.0, 0.0]])]
    indexed = tracks._merge_clusters_unchecked(clusters, n_sigma=1, phi=phi)
    original = tracks._merge_clusters_unchecked(
        clusters, n_sigma=1, phi=phi, candidate_search="exhaustive",
    )
    # The float64 norm rounds to zero after squaring; a direct temporal
    # pruning rule on these unphysical radii would silently lose this edge.
    assert _edge_bytes(original) == ((0, 1, struct.pack("=d", 0.0)),)
    _assert_exact(indexed, original)


def test_extreme_finite_inputs_do_not_hide_reference_overflow():
    separated = [_cluster(0, [[-1e308, 0.0, 0.0]]), _cluster(1, [[1e308, 0.0, 0.0]])]
    for search in ("exhaustive", "time_index"):
        with np.errstate(over="raise"), pytest.raises(FloatingPointError, match="overflow"):
            tracks._merge_clusters_unchecked(separated, n_sigma=1, candidate_search=search)


def test_nonfinite_descriptor_from_finite_events_matches_fallback():
    clusters = [
        _cluster(0, [[0.0, 1e308, 0.0], [1.0, 1e308, 0.0]]),
        _cluster(1, [[100.0, 1e308, 0.0], [101.0, 1e308, 0.0]]),
    ]
    with np.errstate(over="ignore", invalid="ignore"):
        assert not np.isfinite(clusters[0].descriptor(2)[0][1])
        original = tracks._merge_clusters_unchecked(
            clusters, n_sigma=2, candidate_search="exhaustive",
        )
        indexed = tracks._merge_clusters_unchecked(clusters, n_sigma=2)
    assert not original.edges
    _assert_exact(indexed, original)


@pytest.mark.parametrize("sparse", (True, False))
def test_norm_calls_drop_for_sparse_times_without_a_worst_case_semantics_change(monkeypatch, sparse):
    count = 96
    clusters = [_cluster(i, [[float(i * 1000 if sparse else 0), float(i % 7), 0.0]])
                for i in range(count)]
    calls = 0
    norm = np.linalg.norm

    def counted(a):
        nonlocal calls
        calls += 1
        return norm(a)

    monkeypatch.setattr(tracks.np.linalg, "norm", counted)
    original = tracks._merge_clusters_unchecked(
        clusters, n_sigma=1, candidate_search="exhaustive",
    )
    exhaustive_calls = calls
    calls = 0
    indexed = tracks._merge_clusters_unchecked(clusters[::-1], n_sigma=1)
    assert exhaustive_calls == count * (count - 1) // (2 if sparse else 1)
    assert calls == (0 if sparse else exhaustive_calls)
    _assert_exact(indexed, original)
