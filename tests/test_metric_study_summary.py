"""Reporting only: temporary, synthetic host receipts; no TOPSPIN inputs or executor."""
import hashlib
import json

import pytest

from scripts.summarize_fig7_metric import summarize


def js(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def test_missing_prelaunch_and_wall_limit_do_not_introduce_measured_zero(tmp_path):
    js(tmp_path / "preflight.json", {"image": "fixture-img"})
    js(tmp_path / "s/resource.json", {
        "censor_or_error": "prelaunch_disk_guard", "container": None, "removed": None,
        "oom": False, "exit_code": None, "elapsed_s": 0,
    })
    js(tmp_path / "us/attempt.json", {"unit": "us", "image": "fixture-img"})
    js(tmp_path / "us/resource.json", {
        "censor_or_error": "wall_limit", "container": "fixture-cid", "removed": True,
        "oom": False, "exit_code": 124, "elapsed_s": 1801,
    })
    js(tmp_path / "us/backend/active_stage.json", {"stage": "colmap"})
    record = {"stage": "input", "status": "completed"}
    js(tmp_path / "us/backend/stages/01_input.stage.json", {
        "record": record, "record_sha256": hashlib.sha256(b'{"stage":"input","status":"completed"}').hexdigest(),
    })
    result = summarize(tmp_path)
    ms, s, us = (result["conditions"][unit] for unit in ("ms", "s", "us"))
    assert ms["status"] == "not_attempted" and ms["elapsed_s"] is None
    assert s["status"] == us["status"] == "resource_censored"
    assert s["container_removed"] is None and us["container_removed"] is True
    assert all(x["frontend"] is None and x["backend"] is None for x in (ms, s, us))
    assert us["last_recorded_backend_active_stage"] == "colmap"
    assert us["last_completed_backend_stage_checkpoint"] == "input"
    assert result["identical_recording_timeline_and_efast_vs_ms"] is None


def fixture(root, limit):
    arm = root / "s"
    js(root / "preflight.json", {"image": "fixture-img"})
    js(arm / "attempt.json", {"unit": "s", "image": "fixture-img"})
    js(arm / "resource.json", {"censor_or_error": None, "elapsed_s": 1, "removed": True,
                                "exit_code": 0, "oom": False})
    (arm / "frontend").mkdir()
    artifacts = {}
    for name in ("raw_eq4_observations", "views", "window_support", "track_ages"):
        data = name.encode()  # Opaque frontend payloads; reporter verifies bytes, not NPZ internals.
        (arm / "frontend" / (name + ".npz")).write_bytes(data)
        artifacts[name] = {"size_bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    front = {"schema": "esfo-fig7-metric-frontend-v1", "scene": "hubble-diagonal-fast",
             "whole_sequence": True, "unit": "s", "metric_units_per_us": 1e-6, "window_width_ms": 30,
             "event_count": 30, "duration_us": 90001, "logical_window_count": 2, "corner_count": 12,
             "corner_mask_sha256": "a" * 64, "density_kept_corner_count": 10, "hdbscan_noise_count": 2,
             "cluster_count": 1, "track_count": 1, "observation_count": 2, "events_in_eq4_observations": 8,
             "windows_reduced": 0, "max_reduction": 0, "before_track_merge_hdbscan_clusters": {"max": 1},
             "after_track_merge_observations": {"max": 1}, "expected_positive_raw_pairs": 1,
             "expected_raw_correspondence_rows": 1, "archived_ms_arrays_exact": None,
             "input_identity_sha256": "b" * 64, "artifacts": artifacts}
    fsha = js(arm / "frontend/summary.json", front)
    scene = {"scene": front["scene"], "status": "failed", "stages": [{"stage": "colmap_execute", "status": "failed"}],
             "first_failure": {"stage": "colmap", "code": "synthetic_failure"}}
    ssha = js(arm / "backend/scene_result.json", scene)
    js(arm / "backend/backend_summary.json", {
        **scene, "schema": "esfo-fig7-metric-backend-v1", "orbit_accepted": False,
        "scene_result_sha256": ssha, "frontend_support_limit": None,
        "registered_model": {"status": "unavailable", "value": None},
        "frontend_identity": {"input_identity_sha256": front["input_identity_sha256"], "summary_sha256": fsha,
                              "views_sha256": artifacts["views"]["sha256"], "unit": "s", "metric_units_per_us": 1e-6},
        "expected_raw_correspondence_rows_from_track_membership": 1, "pair_stats_limitation": limit,
        "pair_stats": {"raw": {"positive_pairs": 1, "total_rows": 1},
                       "verified": {"positive_pairs": 0, "total_rows": 0}},
    })
    return arm


@pytest.mark.parametrize("limit", [None, "imported_pairs_or_verification_incomplete"])
def test_actual_vs_partial_verification_with_same_numeric_zero(tmp_path, limit):
    fixture(tmp_path, limit)
    rec = summarize(tmp_path)["conditions"]["s"]
    assert rec["frontend"]["hdbscan_non_noise_corner_count"] == 8
    observed, partial = rec["backend"]["complete_pair_stats"], rec["backend"]["partial_pair_stats"]
    if limit is None:
        assert observed["verified"]["total_rows"] == 0 and partial is None
    else:
        assert observed is None and partial["verified"]["total_rows"] == 0
    assert rec["backend"]["accepted_orbit"] is False


@pytest.mark.parametrize("rel,error", [
    ("frontend/track_ages.npz", "track_ages differs"),
    ("backend/scene_result.json", "scene result mismatch"),
])
def test_hash_mismatch_fails_closed(tmp_path, rel, error):
    arm = fixture(tmp_path, None)
    path = arm / rel
    data = path.read_bytes()
    # Same size payload mutation / a whitespace-only JSON serialization mutation.
    path.write_bytes((b"X" + data[1:]) if rel.endswith(".npz") else data + b"\n")
    with pytest.raises(ValueError, match=error):
        summarize(tmp_path)
