"""Archive-only checks for the frozen raw-to-undistorted Eq. (4) path."""

from __future__ import annotations

from dataclasses import asdict
import json

import numpy as np
import pytest

from esfo.colmap import Calibration, undistort_points
from esfo.provenance import file_identity
from esfo.topspin_worker import _write_raw_eq4_observations
from esfo.tracks import TrackObservation
from scripts import report_topspin_review as reporter


CALIBRATION = Calibration(220, 200, 150, 100, .12, -.01, .002, -.001, .001)
IDENTITY_CALIBRATION = Calibration(1, 1, 0, 0, 0, 0, 0, 0, 0)
_raw_eq4_audit = reporter._raw_eq4_audit


def _archives(worker, *, empty=False, identity_correction=False):
    frontend = worker / "work" / "02_frontend"
    frontend.mkdir(parents=True)
    arrays = {
        "track_ids": np.array([1, 3, 1], dtype=np.int64),
        "window_indices": np.array([1, 1, 3], dtype=np.int64),
        "event_counts": np.array([3, 4, 5], dtype=np.int64),
        "time_ms": np.array([30., 30., 90.]),
        "xy": np.array([[55.5, 50.], [10.75, 20.5], [110.25, 40.125]]),
    }
    calibration = IDENTITY_CALIBRATION if identity_correction else CALIBRATION
    if identity_correction:
        arrays["xy"][0] = [0, 0]
    if empty:
        arrays = {key: items[:0] for key, items in arrays.items()}
    offsets = np.array([0, 0, 0, 0] if empty else [0, 2, 2, 3], dtype=np.int64)
    corrected = {
        "offsets": offsets, "track_ids": arrays["track_ids"].copy(),
        "xy": np.concatenate([undistort_points(arrays["xy"][start:end], calibration)
                              for start, end in zip(offsets[:-1], offsets[1:])]),
    }
    raw_path, views_path = (frontend / name for name in ("raw_eq4_observations.npz", "views.npz"))
    _write_raw_eq4_observations(raw_path, tuple(
        TrackObservation(int(track), int(window), time, x, y, int(count))
        for track, window, count, time, (x, y) in zip(*arrays.values(), strict=True)
    ))
    with np.load(raw_path, allow_pickle=False) as stored:
        arrays["opencv_runtime_json"] = stored["opencv_runtime_json"]
    np.savez(views_path, **corrected)
    record = {
        "diagnostics": {"logical_window_count": 3, "observation_count": len(arrays["xy"])},
        "output_files": {
            name: {**file_identity(path), "path": f"/output/{path.relative_to(worker)}"}
            for name, path in (("raw_eq4_observations", raw_path), ("views", views_path))
        },
    }
    input_record = {"input_identity": {
        "calibration": asdict(calibration), "width": 320, "height": 200, "event_count": 100,
    }}
    return raw_path, views_path, arrays, corrected, record, input_record


def _bind_file(record, key, path):
    identity = file_identity(path)
    record["output_files"][key].update({k: identity[k] for k in ("sha256", "size_bytes")})


@pytest.mark.parametrize("empty", [False, True])
def test_raw_eq4_diagnostic_keeps_empty_windows_and_does_not_disclose_coordinates(tmp_path, empty):
    worker = tmp_path.resolve()
    raw, views, _, _, record, inputs = _archives(worker, empty=empty)
    identities = [file_identity(path) for path in (raw, views)]
    report = _raw_eq4_audit(worker, record, inputs)
    assert report["status"] == "available"
    assert report["opencv_runtime"] == reporter._local_opencv_runtime_identity()
    value = report["value"]
    assert value["observation_count"] == (0 if empty else 3)
    assert value["nonempty_window_count"] == (0 if empty else 2)
    assert value["empty_window_count"] == (3 if empty else 1)
    if empty:
        assert value["mean_undistortion_shift_px"] is None
        assert value["max_undistortion_shift_px"] is None
    else:
        assert 0.05 < value["mean_undistortion_shift_px"] <= value["max_undistortion_shift_px"]
    assert '"xy"' not in json.dumps(report) and str(worker) not in json.dumps(report)
    assert [file_identity(path) for path in (raw, views)] == identities


def test_legacy_checkpoint_does_not_backfill_raw_coordinates(tmp_path):
    worker = tmp_path.resolve()
    raw, _, _, _, record, _ = _archives(worker)
    raw.unlink()
    del record["output_files"]["raw_eq4_observations"]
    assert _raw_eq4_audit(worker, record, None) == {
        "status": "unavailable", "reason": "not_archived_by_worker", "value": None,
    }
    assert not raw.exists()


@pytest.mark.parametrize(("key", "field", "value", "message"), [
    ("raw_eq4_observations", "window_indices", np.array([1, 2, 3]), "keys or times differ"),
    ("raw_eq4_observations", "time_ms", np.array([30., 45., 90.]), "keys or times differ"),
    ("raw_eq4_observations", "event_counts", np.array([3, 0, 5]), "invalid raw or corrected"),
    ("raw_eq4_observations", "xy", np.ones((3, 2), dtype=np.float32), "invalid raw or corrected"),
    ("raw_eq4_observations", "opencv_runtime_json", np.array(["{}"]), "invalid archived OpenCV runtime field"),
    ("raw_eq4_observations", "opencv_runtime_json", np.array(b"{}"), "invalid archived OpenCV runtime field"),
    ("raw_eq4_observations", "opencv_runtime_json", np.array("{}"), "invalid archived OpenCV runtime metadata"),
    ("raw_eq4_observations", "opencv_runtime_json", np.array('{"a": 0, "a": 1}'), "duplicate OpenCV runtime"),
])
def test_bound_but_inconsistent_archives_are_rejected(tmp_path, key, field, value, message):
    worker = tmp_path.resolve()
    raw, views, raw_arrays, corrected, record, inputs = _archives(worker)
    path, arrays = (raw, raw_arrays) if key == "raw_eq4_observations" else (views, corrected)
    np.savez(path, **{**arrays, field: value})
    _bind_file(record, key, path)
    with pytest.raises(ValueError, match=message):
        _raw_eq4_audit(worker, record, inputs)


def test_unbound_raw_archive_is_rejected_even_with_valid_shape(tmp_path):
    worker = tmp_path.resolve()
    raw, _, arrays, _, record, inputs = _archives(worker)
    np.savez(raw, **{**arrays, "xy": arrays["xy"] + 0.001})
    with pytest.raises(ValueError, match="recorded file identity differs"):
        _raw_eq4_audit(worker, record, inputs)


@pytest.mark.parametrize("signed_zero", [False, True])
def test_same_build_mismatch_is_an_audit_outcome_not_an_integrity_failure(tmp_path, signed_zero):
    worker = tmp_path.resolve()
    _, views, _, corrected, record, inputs = _archives(worker, identity_correction=signed_zero)
    if signed_zero:
        assert corrected["xy"][0, 0] == 0.0 and not np.signbit(corrected["xy"][0, 0])
        corrected["xy"][0, 0] = -0.0
    else:
        corrected["xy"][0, 0] += 0.125
    np.savez(views, **corrected)
    _bind_file(record, "views", views)
    report = _raw_eq4_audit(worker, record, inputs)
    assert report["status"] == "mismatch"
    assert report["value"] == {
        "observation_count": 3,
        "bitwise_differing_observation_count": 1,
        "max_correction_residual_px": 0.0 if signed_zero else pytest.approx(0.125),
    }
    assert report["artifacts"]["views"]["sha256"] == file_identity(views)["sha256"]
    assert report["opencv_runtime"] == reporter._local_opencv_runtime_identity()


@pytest.mark.parametrize("mode", ["different", "unavailable", "legacy"])
def test_uncomparable_builds_still_check_checkpointed_structure(tmp_path, monkeypatch, mode):
    worker = tmp_path.resolve()
    raw, _, arrays, _, record, inputs = _archives(worker)
    if mode == "legacy":
        del arrays["opencv_runtime_json"]
        np.savez(raw, **arrays)
        _bind_file(record, "raw_eq4_observations", raw)
        reason = "opencv_runtime_not_archived_by_worker"
    elif mode == "different":
        runtime = reporter._local_opencv_runtime_identity()
        runtime["native_sha256"] = "f" * 64 if runtime["native_sha256"] != "f" * 64 else "0" * 64
        monkeypatch.setattr(reporter, "_local_opencv_runtime_identity", lambda: runtime)
        reason = "opencv_build_differs_from_worker"
    else:
        def unpinned():
            raise ValueError("test build unavailable")
        monkeypatch.setattr(reporter, "_local_opencv_runtime_identity", unpinned)
        reason = "opencv_runtime_unavailable_locally"

    def unexpected_recompute(*_args):
        pytest.fail("cannot compare using the current OpenCV build")

    monkeypatch.setattr(reporter, "undistort_points", unexpected_recompute)
    assert _raw_eq4_audit(worker, record, inputs) == {"status": "unavailable", "reason": reason, "value": None}

    np.savez(raw, **{**arrays, "window_indices": np.array([1, 2, 3])})
    _bind_file(record, "raw_eq4_observations", raw)
    with pytest.raises(ValueError, match="keys or times differ"):
        _raw_eq4_audit(worker, record, inputs)
