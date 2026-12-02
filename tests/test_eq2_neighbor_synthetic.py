"""Synthetic Eq. (2) diagnostic: explicit scoring denominators and provenance."""

import numpy as np

from scripts.eq2_neighbors_synthetic import identities, render_events


def test_truth_metrics_separate_missing_mixed_split_and_noncenter():
    truth = np.asarray([0, -1, 1, 0, 0, 1, -1])
    assignments = [(3, [0, 1, 2, 3]), (7, [4]), (12, [6])]
    metrics = identities(assignments, truth, 3)
    assert metrics["missing_ids"] == [2]
    assert metrics["tracks_with_centers"] == 2  # not all three emitted tracks
    assert metrics["represented_ids"] == 2
    assert metrics["assigned_centers"] == 4
    assert metrics["tracks_per_id"] == [2, 1, 0]
    assert metrics["mixed_per_scored_track"] == .5
    assert metrics["split_per_represented_id"] == .5
    assert metrics["minority_per_assigned_center"] == .25


def test_zero_scoring_support_is_not_a_zero_error_rate():
    metrics = identities([], np.array([0, -1]), 1)
    assert metrics["missing_ids"] == [0]
    assert metrics["mixed_per_scored_track"] is None
    assert metrics["split_per_represented_id"] is None
    assert metrics["minority_per_assigned_center"] is None


def test_center_provenance_and_occlusion_after_stable_sort():
    events, truth, n_ids = render_events()
    assert n_ids == 12
    assert np.all(np.diff(events.t_us) >= 0)
    assert np.array_equal(np.bincount(truth[truth >= 0]),
                          [480 if i in (1, 4, 7, 10) else 600 for i in range(12)])
    for j in range(n_ids):
        centers = events.t_us[truth == j]
        assert np.all(centers % 2000 == 80*j+20)
        middle = np.count_nonzero((centers >= 240*2000) & (centers < 360*2000))
        assert middle == (0 if j in (1, 4, 7, 10) else 120)
