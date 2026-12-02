from types import SimpleNamespace

import numpy as np
import pytest

from esfo.audit_fixtures import build_efast_oracle_events
from esfo.colmap import Calibration, IndexedView, expected_raw_correspondence_count, iter_pair_matches
from esfo.data import EventSequence
from esfo.metric_scale_frontend import (
    _expected_raw_counts, _require_exact_arrays, _window_support, _write_physical_track_ages,
    evaluate_frontend, main,
)
from esfo.topspin_worker import _read_views


def test_all_three_share_physical_timeline_efast_and_production_wire_format(tmp_path):
    events = EventSequence.from_arrays(*build_efast_oracle_events(), width=240, height=180)
    cal = Calibration(220, 200, 120, 90, .12, -.01, .002, -.001, .001)
    reports = []
    for unit in ("ms", "s", "us"):
        out = tmp_path / unit
        report = evaluate_frontend(events, cal, unit, out)
        views = _read_views(out / "views.npz")
        assert len(views) == report["logical_window_count"]
        assert sum(len(v.track_ids) for v in views) == report["observation_count"]
        assert report["after_track_merge_observations"]["total"] == report["observation_count"]
        oracle = list(iter_pair_matches(views))
        assert report["expected_positive_raw_pairs"] == len(oracle)
        assert report["expected_raw_correspondence_rows"] == sum(len(pair.matches) for pair in oracle)
        assert report["corner_count"] > 0
        reports.append(report)
    for key in ("event_count", "duration_us", "corner_count", "corner_mask_sha256", "logical_window_count"):
        assert len({report[key] for report in reports}) == 1
    # The fixture has enough structure to exercise the varied metric as well.
    assert len({report["density_kept_corner_count"] for report in reports}) > 1
    with pytest.raises(FileExistsError):
        evaluate_frontend(events, cal, "ms", tmp_path / "ms")


def test_cluster_occupancy_uses_source_times_and_eq4_endpoint_convention():
    ts = [200, 30_200, 30_201, 60_200, 60_201, 90_200, 90_201, 99_200]
    zeros = [0] * len(ts)
    data = EventSequence.from_arrays(ts, zeros, zeros, zeros, width=2, height=2)
    clusters = [
        SimpleNamespace(event_indices=[0, 1, 2, 3, 6]),
        SimpleNamespace(event_indices=[4, 5, 7]),
        SimpleNamespace(event_indices=[2, 4]),
    ]
    result = SimpleNamespace(clustering=SimpleNamespace(clusters=clusters),
                             observations=[SimpleNamespace(window_index=1), SimpleNamespace(window_index=2)])
    before, after = _window_support(data, result, 2)
    assert before.tolist() == [2, 2]
    assert after.tolist() == [1, 1]


@pytest.mark.parametrize(("members", "expected"), [
    ([[], [], []], (0, 0)),
    ([[30], [10], [20]], (0, 0)),
    ([[7, 3_000_000_000], [], [7, 3_000_000_000], [7]], (3, 4)),
    ([[2], [9], [9], [2]], (2, 2)),
])
def test_raw_support_exactly_matches_reference_iterator(members, expected):
    views = tuple(IndexedView(i, i, 30. * i, f"{i}.png", np.array(ids, dtype=np.int64),
                              np.zeros((len(ids), 2))) for i, ids in enumerate(members, 1))
    counts = _expected_raw_counts(views[::-1])
    assert counts == expected
    assert counts[0] == len(list(iter_pair_matches(views)))
    assert counts[1] == expected_raw_correspondence_count(views)


def test_track_ages_use_physical_relative_ms_not_metric_points(tmp_path):
    ts = [8_000_000_000_000_000_000 + offset for offset in (0, 13, 131, 308)]
    events = EventSequence.from_arrays(ts, [0] * 4, [0] * 4, [0] * 4, width=2, height=2)
    track = SimpleNamespace(track_id=33, event_indices=[1, 2], points_txy=np.zeros((2, 3)))
    result = SimpleNamespace(association=SimpleNamespace(tracks=[track]))
    _write_physical_track_ages(tmp_path / "out.npz", result, events)
    with np.load(tmp_path / "out.npz", allow_pickle=False) as archive:
        assert archive["track_ids"].tolist() == [33]
        assert archive["duration_ms"].tolist() == [0.131 - 0.013]


def test_parity_rejects_signed_zero_drift(tmp_path):
    old, new = (tmp_path / name for name in ("old.npz", "new.npz"))
    np.savez(old, xy=np.array([0.]))
    np.savez(new, xy=np.array([0.]))
    _require_exact_arrays(old, new)
    np.savez(new, xy=np.array([-0.]))
    with pytest.raises(ValueError, match="byte level"):
        _require_exact_arrays(old, new)


@pytest.mark.parametrize(("unit", "extra"), [
    ("ms", []), ("ms", ["--baseline-eq4", "x"]), ("s", ["--baseline-views", "x"]),
])
def test_scope_guards_precede_any_public_read(tmp_path, unit, extra):
    with pytest.raises(SystemExit):
        main(["--unit", unit, "--raw-root", "none", "--archive-root", "none",
              "--output", str(tmp_path / "output"), *extra])
