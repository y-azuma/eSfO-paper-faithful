from types import SimpleNamespace

import numpy as np
import pytest

from esfo.audit_fixtures import build_efast_oracle_events
from esfo.colmap import Calibration
from esfo.data import EventSequence
from esfo.metric_scale_frontend import (
    _require_exact_arrays, _window_support, evaluate_frontend, main,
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
