"""Synthetic TOPSPIN-format pipeline tests; no public scenes or real COLMAP."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path
import sqlite3
import struct
from types import SimpleNamespace

import gtsam
import numpy as np
import pytest

from esfo import topspin_worker as worker
from esfo.metric_scale_backend import run_metric_backend
from esfo.colmap import Calibration, iter_pair_matches
from esfo.gtsam_backend import (
    OrbitFactorKeys, OrbitOptimizationTermination, count_nonpositive_depth_factors,
)
from esfo.provenance import canonical_hash, file_identity
from esfo.topspin_coordinate_audit import opencv_coordinate_runtime_identity
from esfo.topspin_input import VerifiedTopspinScene
from esfo.tracks import TrackObservation


WINDOWS = 5
POINT_COUNT = 16
FREQUENCY_HZ = 6.25
CALIBRATION = Calibration(220, 200, 150, 100, 0.2, 0.0, 0.0, 0.0, 0.0)
POINTS = np.column_stack((
    np.linspace(-0.2, 0.2, POINT_COUNT),
    0.09 * np.sin(np.arange(POINT_COUNT)),
    np.linspace(5.0, 5.9, POINT_COUNT),
))


def _pose(window):
    phase = 2.0 * math.pi * FREQUENCY_HZ * (window * 0.03 - 0.03)
    c, s = math.cos(phase), math.sin(phase)
    rotation = np.asarray([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
    center = 0.25 * np.asarray([c, s, 0.0])
    return (math.cos(phase / 2), 0, 0, -math.sin(phase / 2)), rotation, -rotation @ center


def _undistorted(window):
    _, rotation, translation = _pose(window)
    point_c = POINTS @ rotation.T + translation
    return (
        point_c[:, :2] / point_c[:, 2, None]
        * [CALIBRATION.fx, CALIBRATION.fy] + [CALIBRATION.cx, CALIBRATION.cy]
    )


@pytest.fixture
def scene(tmp_path):
    path = tmp_path / "events.npz"
    # Exactly eight 20-ms windows, integer mean x in the first FFT harmonic.
    t_us = np.asarray([0, *range(30_000, 180_000, 20_000), 180_000], dtype=np.int64)
    x = np.asarray([80, 80, 94, 100, 94, 80, 66, 60, 66, 66], dtype=np.int16)
    np.savez(
        path, t=t_us, x=x, y=np.zeros_like(x), p=np.zeros(len(x), dtype=np.uint8),
    )
    content = path.read_bytes()
    identity = {"converted_files": {
        "events.npz": {"sha256": hashlib.sha256(content).hexdigest(), "size_bytes": len(content)},
    }}
    return VerifiedTopspinScene(
        "synthetic", 320, 200, CALIBRATION, len(x), path, json.dumps(identity),
    )


@pytest.fixture
def synthetic_frontend(monkeypatch):
    observations = []
    for window in range(1, WINDOWS + 1):
        xy = _undistorted(window)
        principal = np.asarray([CALIBRATION.cx, CALIBRATION.cy])
        focal = np.asarray([CALIBRATION.fx, CALIBRATION.fy])
        normalized = (xy - principal) / focal
        radial = 1.0 + CALIBRATION.k1 * np.sum(normalized**2, axis=1)
        distorted = normalized * radial[:, None] * focal + principal
        observations.extend(
            TrackObservation(track, window, 30.0 * window, x, y, 1)
            for track, (x, y) in enumerate(distorted)
        )
    front_end = SimpleNamespace(
        observations=tuple(observations),
        corner_mask=np.asarray([True, False, True]),
        density=SimpleNamespace(kept_indices=np.asarray([0, 2])),
        clustering=SimpleNamespace(clusters=(0, 1), metadata={"noise_count": 0}),
        association=SimpleNamespace(
            tracks=tuple(SimpleNamespace(
                track_id=track,
                points_txy=np.asarray([[30.0, 1.0, 1.0], [150.0, 1.0, 1.0]]),
            ) for track in range(POINT_COUNT)),
            diagnostics=SimpleNamespace(
                merged_track_count=1,
                temporally_overlapping_cluster_pair_count=2,
                temporally_overlapping_track_count=1,
            ),
        ),
    )
    calls = []

    def run(events):
        calls.append(events)
        assert len(events) == 10
        return front_end

    monkeypatch.setattr(worker, "run_frontend_raw", run)
    return front_end, calls


def _new_database(path):
    with sqlite3.connect(path) as connection:
        connection.executescript("""
            CREATE TABLE cameras(camera_id INTEGER PRIMARY KEY, model, width,
                height, params, prior_focal_length);
            CREATE TABLE images(image_id INTEGER PRIMARY KEY, name, camera_id,
                prior_qw, prior_qx, prior_qy, prior_qz, prior_tx, prior_ty, prior_tz);
            CREATE TABLE keypoints(image_id INTEGER PRIMARY KEY, rows, cols, data);
            CREATE TABLE descriptors(image_id INTEGER PRIMARY KEY, rows, cols, data);
            CREATE TABLE matches(pair_id INTEGER PRIMARY KEY, rows, cols, data);
            CREATE TABLE two_view_geometries(pair_id INTEGER PRIMARY KEY, rows,
                cols, data, config, F, E, H, qvec, tvec);
        """)


@pytest.fixture
def synthetic_colmap(monkeypatch):
    calls = []

    def install(*, no_model=False, invalid_matches=False, mapper_exit=0,
                degenerate_geometry=False, incomplete_geometry=False):
        def runner(argv, log):
            command = argv[1]
            calls.append(command)
            output = {key: Path(value) for key, value in zip(argv[2::2], argv[3::2])}
            source = log.parents[2] / "02_frontend" / "views.npz"
            views = worker._read_views(source)
            if command == "database_creator":
                _new_database(output["--database_path"])
            elif command == "matches_importer":
                assert argv[argv.index("--match_type") + 1] == "raw"
                pairs = tuple(iter_pair_matches(views))
                assert len(pairs) == 10
                with sqlite3.connect(output["--database_path"]) as connection:
                    rows = [
                        (pair.pair_id, len(pair.matches), 2, pair.matches.tobytes())
                        for pair in pairs
                    ]
                    connection.executemany(
                        "INSERT INTO matches VALUES (?,?,?,?)",
                        rows[:-1] if invalid_matches else rows,
                    )
                    geometry = ([(pair_id, 0, 2, None, 1) for pair_id, *_ in rows]
                                if degenerate_geometry else [(*row, 2) for row in rows])
                    connection.executemany(
                        "INSERT INTO two_view_geometries(pair_id,rows,cols,data,config) "
                        "VALUES (?,?,?,?,?)", geometry[:-1] if incomplete_geometry else geometry,
                    )
            elif command == "mapper":
                assert argv[argv.index("--Mapper.ba_refine_focal_length") + 1] == "0"
                if mapper_exit:
                    stderr = log.with_suffix(".stderr.txt")
                    stderr.write_text(
                        "W1201 03:28:12.868659 95 incremental_mapper.cc:349] "
                        "No images with matches found in the database\n"
                        "E1201 03:28:12.868829 94 sfm.cc:266] failed to create sparse model\n",
                        encoding="utf-8",
                    )
                    raise worker.ColmapCommandExit(command, mapper_exit, stderr)
                if not no_model:
                    model = output["--output_path"] / "0"
                    model.mkdir()
                    for name, count in (
                        ("cameras", 1), ("images", WINDOWS), ("points3D", POINT_COUNT),
                    ):
                        (model / f"{name}.bin").write_bytes(struct.pack("<Q", count))
            elif command == "model_converter":
                model = output["--output_path"]
                (model / "cameras.txt").write_text("1 PINHOLE 320 200 220 200 150 100\n")
                image_lines = []
                for view in views:
                    q, _, translation = _pose(view.window_index)
                    image_lines.append(" ".join(map(str, (
                        view.image_id, *q, *map(float, translation), 1, view.image_name,
                    ))))
                    image_lines.append(" ".join(
                        f"{float(x)} {float(y)} {100 + int(track_id)}"
                        for track_id, (x, y) in zip(
                            view.track_ids, view.keypoints_xy.astype(np.float32),
                        )
                    ))
                (model / "images.txt").write_text("\n".join(image_lines) + "\n")
                point_lines = []
                for track, point in enumerate(POINTS):
                    features = [
                        f"{view.image_id} {track}" for view in views
                    ]
                    point_lines.append(" ".join(map(str, (
                        100 + track, *map(float, point), 0, 0, 0, 0.0, *features,
                    ))))
                (model / "points3D.txt").write_text("\n".join(point_lines) + "\n")
            else:
                pytest.fail(f"unexpected COLMAP command {command}")
            for stream in ("stdout", "stderr"):
                log.with_suffix(f".{stream}.txt").write_text("synthetic transport fixture\n")
            return {"command": command, "synthetic": True}

        monkeypatch.setattr(worker, "_command_runner", lambda _executable: runner)
        return calls

    return install


def _run(scene, root):
    return worker.run_topspin_worker(
        scene, root, code_identity={"synthetic": True}, dependencies={"synthetic": True},
        colmap_executable=Path("/not/executed/colmap"),
    )


def _result(root):
    return json.loads((root / "scene_result.json").read_text())


def _diagnostic_checkpoint(path, scene, observations):
    path.mkdir()
    views = worker.build_undistorted_views(
        observations, max_window_index=WINDOWS, calibration=scene.calibration,
    )
    worker._write_views(path / "views.npz", views)
    data = {
        "schema": "esfo-fig7-metric-frontend-v1", "scene": scene.scene_name,
        "unit": "s", "metric_units_per_us": 1e-6, "logical_window_count": WINDOWS,
        "observation_count": len(observations),
        "input_identity_sha256": canonical_hash(scene.input_identity),
        "artifacts": {"views": file_identity(path / "views.npz")},
    }
    (path / "summary.json").write_text(json.dumps(data))


def _metric_run(scene, checkpoint, out):
    return run_metric_backend(
        scene, checkpoint, out, code={"synthetic": True}, dependencies={"synthetic": True},
        colmap_executable=Path("/not/executed/colmap"),
    )


@pytest.mark.parametrize("empty_verified", [False, True])
def test_metric_diagnostic_runs_shared_backend_with_real_graph(
    scene, tmp_path, synthetic_frontend, synthetic_colmap, empty_verified,
):
    commands = synthetic_colmap(mapper_exit=int(empty_verified), degenerate_geometry=empty_verified)
    checkpoint, out = tmp_path / "handoff", tmp_path / "backend"
    _diagnostic_checkpoint(checkpoint, scene, synthetic_frontend[0].observations)
    result = _metric_run(scene, checkpoint, out)
    assert not synthetic_frontend[1]
    assert result["frontend_support_limit"] is None
    assert result["pair_stats_limitation"] is None
    raw = result["pair_stats"]["raw"]
    pairs = WINDOWS * (WINDOWS - 1) // 2
    assert raw == dict(recorded_pairs=pairs, positive_pairs=pairs, total_rows=pairs * POINT_COUNT,
                       max_rows_per_pair=POINT_COUNT, pairs_ge15=pairs, pairs_ge25=0)
    assert result["expected_raw_correspondence_rows_from_track_membership"] == raw["total_rows"]
    assert result["orbit_accepted"] is not empty_verified
    assert commands[:3] == ["database_creator", "matches_importer", "mapper"]
    if empty_verified:
        assert result["pair_stats"]["verified"]["total_rows"] == 0
        assert result["pair_stats"]["verified"]["recorded_pairs"] == pairs
        assert result["first_failure"]["detail_code"] == "no_verified_pairs"
    else:
        assert result["pair_stats"]["verified"] == raw
        assert [s["stage"] for s in result["stages"]] == [s for s, _ in worker.STAGES]
    with pytest.raises(FileExistsError):
        _metric_run(scene, checkpoint, out)


def test_metric_diagnostic_tampering_and_no_measurement_are_not_verified_zero(
    scene, tmp_path, monkeypatch,
):
    checkpoint, out = tmp_path / "handoff", tmp_path / "backend"
    _diagnostic_checkpoint(checkpoint, scene, [])
    monkeypatch.setattr(worker, "_command_runner", lambda _: lambda *a: 1 / 0)
    report = _metric_run(scene, checkpoint, out)
    assert report["expected_raw_correspondence_rows_from_track_membership"] == 0
    assert report["frontend_support_limit"] == "no_eq4_observations"
    assert report["pair_stats"] is None
    assert report["pair_stats_limitation"] == "no_confirmed_completed_matches_import"
    assert report["first_failure"]["stage"] == "colmap"
    with (checkpoint / "views.npz").open("ab") as file:
        file.write(b"changed")
    with pytest.raises(ValueError, match="digest"):
        _metric_run(scene, checkpoint, tmp_path / "unused")


def test_success_preserves_exact_artifacts_and_distortion(
    scene, tmp_path, synthetic_frontend, synthetic_colmap,
) -> None:
    commands = synthetic_colmap()
    root = tmp_path / "work"
    _run(scene, root)
    payload = _result(root)
    assert commands == ["database_creator", "matches_importer", "mapper", "model_converter"]
    assert payload["status"] == "completed"
    assert payload["first_failure"] is None
    assert [(item["stage"], item["status"]) for item in payload["stages"]] == [
        (stage, "completed") for stage, _ in worker.STAGES
    ]
    assert payload["diagnostics"]["frequency"]["value"]["frequency_hz"] == FREQUENCY_HZ
    assert payload["diagnostics"]["frontend"]["value"]["hdbscan_repeat_labels_equal"] is None
    data = payload["diagnostics"]["optimization"]["value"]
    assert data["factor_count"] == WINDOWS * POINT_COUNT
    assert data["final_nonpositive_depth_count"] == 0
    paired = data["matched_colmap_comparison"]
    assert paired["matched_observation_count"] == WINDOWS * POINT_COUNT
    assert paired["status"] == "available"
    assert paired["colmap"]["max_px"] < 1e-7
    assert paired["orbit_after"]["max_px"] < 1e-7
    assert set(payload["unavailable_metrics"]) == {
        "cad_icp_error_mm", "frequency_error", "rotation_axis_error",
    }
    assert all(metric["status"] == "unavailable" and metric["value"] is None
               for metric in payload["unavailable_metrics"].values())
    front_root = root / "work" / "02_frontend"
    stored = worker._read_views(front_root / "views.npz")
    expected = _undistorted(1)
    original_distorted = [(
        item.x, item.y,
    ) for item in synthetic_frontend[0].observations[:POINT_COUNT]]
    assert np.max(np.abs(expected - original_distorted)) > 0.001
    np.testing.assert_allclose(stored[0].keypoints_xy, expected, rtol=0, atol=1e-7)
    raw_path = front_root / "raw_eq4_observations.npz"
    raw_record = payload["stages"][1]["output_files"]["raw_eq4_observations"]
    assert raw_record == file_identity(raw_path)
    source = synthetic_frontend[0].observations
    with np.load(raw_path, allow_pickle=False) as raw:
        assert set(raw.files) == {"track_ids", "window_indices", "event_counts", "time_ms", "xy",
                                  "opencv_runtime_json"}
        assert json.loads(raw["opencv_runtime_json"].item()) == opencv_coordinate_runtime_identity()
        for column, attribute, dtype in (
            ("track_ids", "track_id", np.int64), ("window_indices", "window_index", np.int64),
            ("event_counts", "event_count", np.int64), ("time_ms", "time_ms", np.float64),
        ):
            assert raw[column].dtype == dtype
            np.testing.assert_array_equal(raw[column], [getattr(item, attribute) for item in source])
        assert raw["xy"].dtype == np.float64
        np.testing.assert_array_equal(raw["xy"], [(item.x, item.y) for item in source])
    with np.load(front_root / "track_ages.npz", allow_pickle=False) as ages:
        np.testing.assert_array_equal(ages["track_ids"], np.arange(POINT_COUNT))
        np.testing.assert_array_equal(ages["duration_ms"], np.full(POINT_COUNT, 120.0))
    opt_root = root / "work" / "07_optimization"
    with np.load(opt_root / "matched_reprojection.npz", allow_pickle=False) as residuals:
        assert residuals["keys"].shape == (WINDOWS * POINT_COUNT, 5)
        assert residuals["orbit_residual_xy"].shape == (WINDOWS * POINT_COUNT, 2)
    with np.load(opt_root / "orbit_and_points.npz", allow_pickle=False) as result:
        assert result["final_points_w"].shape == (POINT_COUNT, 3)
        assert result["colmap_registered_centers_w"].shape == (WINDOWS, 3)
    with pytest.raises(ValueError, match="terminal scene result"):
        _run(scene, root)
    assert len(synthetic_frontend[1]) == 1


def test_empty_raw_eq4_artifact_is_typed_and_does_not_fabricate_observations(tmp_path):
    path = tmp_path / "raw_eq4_observations.npz"
    worker._write_raw_eq4_observations(path, ())
    with np.load(path, allow_pickle=False) as raw:
        assert raw["xy"].shape == (0, 2) and raw["xy"].dtype == np.float64
        for column in ("track_ids", "window_indices", "event_counts", "time_ms"):
            assert raw[column].shape == (0,)
        assert raw["time_ms"].dtype == np.float64
        assert all(raw[column].dtype == np.int64 for column in ("track_ids", "window_indices", "event_counts"))


@pytest.mark.parametrize(("flags", "failure_stage", "failure_code", "detail_code", "count"), [
    ({"no_model": True}, "colmap", "colmap_method_failure", "no_model", 3),
    ({"invalid_matches": True}, "colmap_validation", "colmap_validator_failure", "match_count_mismatch", 4),
    ({"mapper_exit": 1, "degenerate_geometry": True}, "colmap", "colmap_method_failure", "no_verified_pairs", 3),
    ({"mapper_exit": 1}, "colmap", "colmap_execution_failure", "ColmapCommandExit", 3),
    ({"mapper_exit": 1, "degenerate_geometry": True, "incomplete_geometry": True},
     "colmap", "colmap_execution_failure", "ColmapCommandExit", 3),
    ({"mapper_exit": 2, "degenerate_geometry": True}, "colmap", "colmap_execution_failure", "ColmapCommandExit", 3),
])
def test_first_colmap_failure_stops_and_preserves_completed_diagnostics(
    scene, tmp_path, synthetic_frontend, synthetic_colmap,
    flags, failure_stage, failure_code, detail_code, count,
) -> None:
    commands = synthetic_colmap(**flags)
    root = tmp_path / "run"
    _run(scene, root)
    payload = _result(root)
    assert len(commands) == count
    assert len(payload["stages"]) == count
    assert payload["status"] == "failed"
    assert payload["stages"][-1]["status"] == "failed"
    assert payload["first_failure"]["stage"] == failure_stage
    assert payload["first_failure"]["code"] == failure_code
    assert payload["first_failure"]["detail_code"] == detail_code
    assert payload["diagnostics"]["input"]["status"] == "available"
    assert payload["diagnostics"]["frontend"]["status"] == "available"
    assert payload["diagnostics"]["colmap"]["status"] == "unavailable"
    assert payload["diagnostics"]["frequency"]["status"] == "unavailable"
    assert not (root / "work" / "05_frequency").exists()


def test_missing_or_changed_event_input_stops_before_frontend(
    scene, tmp_path, synthetic_frontend,
) -> None:
    scene.events_path.write_bytes(b"changed after input identity")
    root = tmp_path / "run"
    _run(scene, root)
    payload = _result(root)
    assert payload["status"] == "failed"
    assert payload["first_failure"]["stage"] == "input"
    assert payload["first_failure"]["code"] == "input_validation_failure"
    assert len(payload["stages"]) == 1
    assert not synthetic_frontend[1]


def test_worker_resumes_only_completed_prefix_checkpoints(
    scene, tmp_path, synthetic_frontend, synthetic_colmap, monkeypatch,
) -> None:
    commands = synthetic_colmap()
    root = tmp_path / "run"
    original = worker.run_reference_pipeline

    class InterruptedBetweenStages(Exception):
        pass

    def stop_after_prefix(stages, **kwargs):
        result = original(stages[:4], **kwargs)
        assert result.completed and len(result.records) == 4
        raise InterruptedBetweenStages

    with monkeypatch.context() as patch:
        patch.setattr(worker, "run_reference_pipeline", stop_after_prefix)
        with pytest.raises(InterruptedBetweenStages):
            _run(scene, root)
    assert not (root / "scene_result.json").exists()
    previous = {file.name: file.read_bytes() for file in (root / "stages").glob("*.json")}
    _run(scene, root)
    payload = _result(root)
    assert payload["status"] == "completed"
    assert payload["resumed_stages"] == ["input", "frontend", "colmap_execute", "colmap_validate"]
    assert {name: (root / "stages" / name).read_bytes() for name in previous} == previous
    assert len(commands) == 4
    assert len(synthetic_frontend[1]) == 1


def test_final_cheirality_keeps_evidence_but_fails_scene(
    scene, tmp_path, synthetic_frontend, synthetic_colmap, monkeypatch,
) -> None:
    synthetic_colmap()
    original = worker.optimize_orbit_graph_with_diagnostics

    def force_one_point_behind(graph, initial, bindings):
        result = original(graph, initial, bindings)
        values = gtsam.Values(result.values)
        key = OrbitFactorKeys.conventional(0).point_w
        point = values.atPoint3(key).copy()
        point[2] = -5.0
        values.erase(key)
        values.insert(key, point)
        count = count_nonpositive_depth_factors(values, bindings)
        assert count == WINDOWS
        return replace(
            result,
            values=values,
            diagnostics=replace(result.diagnostics, final_nonpositive_depth_count=count),
        )

    monkeypatch.setattr(worker, "optimize_orbit_graph_with_diagnostics", force_one_point_behind)
    root = tmp_path / "run"
    _run(scene, root)
    payload = _result(root)
    assert payload["status"] == "failed"
    assert payload["first_failure"]["code"] == "final_nonpositive_depth"
    assert payload["first_failure"]["stage"] == "metrics"
    assert payload["stages"][-2]["status"] == "completed"
    assert payload["stages"][-1]["status"] == "failed"
    data = payload["diagnostics"]["optimization"]["value"]
    assert data["final_nonpositive_depth_count"] == WINDOWS
    assert data["orbit_reprojection"]["after_primary"] == {
        "status": "unavailable", "reason": "final_nonpositive_depth", "value": None,
    }
    assert data["matched_colmap_comparison"]["status"] == "unavailable"
    matched = root / "work" / "07_optimization" / "matched_reprojection.npz"
    with np.load(matched, allow_pickle=False) as residuals:
        assert residuals["keys"].shape == (WINDOWS * POINT_COUNT, 5)
        assert residuals["orbit_residual_xy"].shape == (0, 2)


@pytest.mark.parametrize(
    ("iteration_count", "damping", "code"),
    [(100, 0.001, "optimizer_maximum_iterations"),
     (2, 100_000.0, "optimizer_lambda_upper_bound")],
)
def test_lm_limit_keeps_checkpoint_and_invalidates_primary_report(
    scene, tmp_path, synthetic_frontend, synthetic_colmap, monkeypatch,
    iteration_count, damping, code,
) -> None:
    synthetic_colmap()
    original = worker.optimize_orbit_graph_with_diagnostics

    def limit(graph, initial, bindings):
        result = original(graph, initial, bindings)
        return replace(result, termination=OrbitOptimizationTermination(
            iteration_count, 100, damping, 100_000.0,
            result.termination.initial_error, result.termination.final_error,
        ))

    monkeypatch.setattr(worker, "optimize_orbit_graph_with_diagnostics", limit)
    root = tmp_path / "run"
    _run(scene, root)
    payload = _result(root)
    assert payload["status"] == "failed"
    assert payload["first_failure"]["code"] == code
    assert payload["stages"][-2]["status"] == "completed"
    data = payload["diagnostics"]["optimization"]["value"]
    assert data["termination"]["iterations"] == iteration_count
    assert data["termination"]["final_lambda"] == damping
    for name in ("before_primary", "after_primary"):
        assert data["orbit_reprojection"][name] == {
            "status": "unavailable", "reason": code, "value": None,
        }
    assert data["orbit_reprojection"]["after_in_front"]["diagnostic_only"] is True
    assert data["matched_colmap_comparison"] == {
        "status": "unavailable", "reason": code, "value": None,
    }
