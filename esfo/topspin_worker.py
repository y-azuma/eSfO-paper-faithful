"""Stage-boundary TOPSPIN adapter for the frozen eSfO reference method.

This worker is intended to run in a bounded, CPU-only scene container. It
does not select scenes, adapt parameters, load pickles, or retry failures.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import re
import subprocess
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .colmap import (
    COLMAP_TAG_COMMIT, IndexedView, ModelSummary, assert_colmap_version,
    build_undistorted_views, extract_text_model,
)
from .config import REFERENCE_FRONTEND
from .evaluation import (
    FinalNonpositiveDepthError, build_orbit_reprojection_report, classify_scene_failure,
    require_reference_lm_termination,
)
from .frequency import initialize_frequency_fft_raw
from .frontend import run_frontend_raw
from .geometry import fit_orbit_geometry, initialize_r0
from .gtsam_backend import OrbitFactorKeys, optimize_orbit_graph_with_diagnostics
from .pipeline import PipelineStage, StageExecution, run_reference_pipeline
from .provenance import (
    atomic_write_json, canonical_hash, dependency_manifest, file_identity, source_tree_hash,
)
from .reference_colmap import ColmapCommandExit, execute_known_correspondences, validate_known_correspondences
from .reference_graph import build_reference_graph
from .topspin_coordinate_audit import opencv_coordinate_runtime_identity
from .topspin_input import (
    TOPSPIN_SCENES, VerifiedTopspinScene, inspect_topspin_scene, load_topspin_scene,
)
from .topspin_reprojection import build_topspin_reprojection_comparison
from .topspin_supervisor import assert_topspin_container_memory_limit
from .tracks import TrackObservation


STAGES = (
    ("input", "input"),
    ("frontend", "frontend"),
    ("colmap_execute", "colmap"),
    ("colmap_validate", "colmap_validation"),
    ("frequency", "frequency"),
    ("geometry", "geometry"),
    ("optimization", "optimization"),
    ("scene_report", "metrics"),
)
UNAVAILABLE = {
    name: {"status": "unavailable", "reason": "no_authenticated_reference", "value": None}
    for name in ("frequency_error", "cad_icp_error_mm", "rotation_axis_error")
}

_IN_IMAGE_REPOSITORY = Path("/opt/esfo")
_COLMAP_EXECUTABLE = Path("/usr/local/bin/colmap")
_COLMAP_BINARY_SHA256 = "94e23e91028950818ff9fe7fa5b3dbead7bd2e0ba3d3ef165eb533e47e9f846b"
_COLMAP_HELP_SHA256 = "d2bc1a7cee8b64528177c552ab70ef993cb602e1ee70d7e97ee36cb936bfa878"
_PACKAGES = {
    "numpy": "1.26.4", "scipy": "1.13.0", "hdbscan": "0.8.33",
    "scikit-learn": "1.4.2", "joblib": "1.4.2", "threadpoolctl": "3.5.0",
    "Cython": "0.29.37", "gtsam": "4.2", "opencv-python-headless": "4.9.0.80",
}


def _write_views(path: Path, views: Sequence[IndexedView]) -> None:
    lengths = [len(view.track_ids) for view in views]
    np.savez(
        path, offsets=np.cumsum([0, *lengths], dtype=np.int64),
        track_ids=np.concatenate([view.track_ids for view in views]),
        xy=np.concatenate([view.keypoints_xy for view in views], axis=0),
    )


def _write_raw_eq4_observations(path: Path, observations: Sequence[TrackObservation]) -> None:
    """Archive already-computed raw means; this file is not used by eSfO."""
    count = len(observations)
    np.savez(
        path,
        track_ids=np.fromiter((item.track_id for item in observations), np.int64, count=count),
        window_indices=np.fromiter((item.window_index for item in observations), np.int64, count=count),
        event_counts=np.fromiter((item.event_count for item in observations), np.int64, count=count),
        time_ms=np.fromiter((item.time_ms for item in observations), np.float64, count=count),
        xy=np.asarray([(item.x, item.y) for item in observations], dtype=np.float64).reshape(-1, 2),
        opencv_runtime_json=np.asarray(json.dumps(opencv_coordinate_runtime_identity(), sort_keys=True)),
    )


def _read_views(path: Path) -> tuple[IndexedView, ...]:
    with np.load(path, allow_pickle=False) as stored:
        offsets, track_ids, xy = (stored[key] for key in ("offsets", "track_ids", "xy"))
    if (
        offsets.ndim != 1 or offsets.dtype != np.int64 or offsets.size < 2
        or offsets[0] != 0 or offsets[-1] != len(track_ids)
        or np.any(np.diff(offsets) < 0) or xy.shape != (len(track_ids), 2)
    ):
        raise ValueError("invalid indexed-view checkpoint")
    return tuple(
        IndexedView(
            image_id=i, window_index=i, time_ms=i * REFERENCE_FRONTEND.track_window_ms,
            image_name=f"window_{i:06d}.png",
            track_ids=track_ids[left:right], keypoints_xy=xy[left:right],
        )
        for i, (left, right) in enumerate(zip(offsets[:-1], offsets[1:]), 1)
    )


def _json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"invalid stage result: {path.name}")
    return payload


def _write(path: Path, payload: Any) -> Path:
    atomic_write_json(path, payload)
    return path


def _command_runner(executable: Path) -> Callable[[Sequence[str], Path], dict[str, Any]]:
    def run(logical_argv: Sequence[str], log: Path) -> dict[str, Any]:
        if not logical_argv or logical_argv[0] != "colmap":
            raise ValueError("expected the pinned logical COLMAP invocation")
        argv = [str(executable), *logical_argv[1:]]
        stdout_path, stderr_path = log.with_suffix(".stdout.txt"), log.with_suffix(".stderr.txt")
        with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
            result = subprocess.run(argv, stdout=stdout, stderr=stderr, check=False)
        if result.returncode != 0:
            raise ColmapCommandExit(logical_argv[1], result.returncode, stderr_path)
        return {
            "argv": argv, "returncode": result.returncode,
            "stdout": file_identity(stdout_path), "stderr": file_identity(stderr_path),
        }
    return run


def run_topspin_worker(
    scene: VerifiedTopspinScene,
    work_root: Path,
    *,
    code_identity: Mapping[str, Any],
    dependencies: Mapping[str, Any],
    colmap_executable: Path,
) -> dict[str, Any]:
    """Execute the eight frozen stages with verified inputs and no fallback."""
    return _run_topspin_stages(
        scene, work_root, code_identity=code_identity, dependencies=dependencies,
        colmap_executable=colmap_executable,
    )


def _run_topspin_stages(
    scene: VerifiedTopspinScene,
    work_root: Path,
    *,
    code_identity: Mapping[str, Any],
    dependencies: Mapping[str, Any],
    colmap_executable: Path,
    diagnostic_frontend: Callable[[Path], StageExecution] | None = None,
    diagnostic_identity: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Shared stage graph; an external frontend must carry a diagnostic identity."""
    if (diagnostic_frontend is None) != (diagnostic_identity is None):
        raise ValueError("diagnostic frontend and identity must be supplied together")
    work_root = work_root.resolve()
    work_root.mkdir(parents=True, exist_ok=True)
    if (work_root / "scene_result.json").exists():
        raise ValueError("a terminal scene result already exists")
    work = work_root / "work"
    reports: dict[str, tuple[str, str]] = {
        "input": ("01_input", "input.json"),
        "frontend": ("02_frontend", "frontend.json"),
        "colmap_execute": ("03_colmap_execute", "execution.json"),
        "colmap": ("04_colmap_validate", "colmap.json"),
        "frequency": ("05_frequency", "frequency.json"),
        "geometry": ("06_geometry", "geometry.json"),
        "optimization": ("07_optimization", "optimization.json"),
        "scene_report": ("08_scene_report", "scene.json"),
    }

    def read(name: str) -> dict[str, Any]:
        directory, filename = reports[name]
        return _json(work / directory / filename)

    def save(name: str, directory: Path, data: dict[str, Any]) -> Path:
        return _write(directory / reports[name][1], data)

    def views_from_checkpoint() -> tuple[IndexedView, ...]:
        return _read_views(work / "02_frontend" / "views.npz")

    def selected() -> ModelSummary:
        return ModelSummary(**read("colmap_execute")["selected_model"])

    def read_model(views: Sequence[IndexedView]):
        summary = selected()
        return extract_text_model(
            work / "03_colmap_execute" / "models_txt" / str(summary.directory_id),
            summary=summary, views=views, calibration=scene.calibration,
            width=scene.width, height=scene.height,
        )

    def input_stage(directory: Path) -> StageExecution:
        events = load_topspin_scene(scene)
        data = {
            "event_count": len(events), "sensor": [scene.width, scene.height],
            "duration_us": int(events.t_us[-1]) - int(events.t_us[0]),
            "first_event_t_us": int(events.t_us[0]), "last_event_t_us": int(events.t_us[-1]),
            "timestamp_unit": "microseconds", "input_identity": scene.input_identity,
            "whole_sequence": True,
        }
        return StageExecution({"input": save("input", directory, data)}, {
            key: data[key] for key in ("event_count", "duration_us", "timestamp_unit")
        })

    def frontend_stage(directory: Path) -> StageExecution:
        events = load_topspin_scene(scene)
        result = run_frontend_raw(events)
        duration_ms = (int(events.t_us[-1]) - int(events.t_us[0])) / 1000.0
        views = build_undistorted_views(
            result.observations, max_window_index=math.floor(
                duration_ms / REFERENCE_FRONTEND.track_window_ms,
            ) - 1, calibration=scene.calibration,
        )
        views_path = directory / "views.npz"
        _write_views(views_path, views)
        track_path = directory / "track_ages.npz"
        np.savez(
            track_path,
            track_ids=np.asarray([track.track_id for track in result.association.tracks], dtype=np.int64),
            duration_ms=np.asarray([
                track.points_txy[-1, 0] - track.points_txy[0, 0]
                for track in result.association.tracks
            ], dtype=np.float64),
        )
        raw_eq4_path = directory / "raw_eq4_observations.npz"
        _write_raw_eq4_observations(raw_eq4_path, result.observations)
        association = result.association.diagnostics
        data = {
            "event_count": len(events),
            "corner_count": int(np.count_nonzero(result.corner_mask)),
            "density_kept_corner_count": int(result.density.kept_indices.size),
            "hdbscan_noise_count": int(result.clustering.metadata["noise_count"]),
            "cluster_count": len(result.clustering.clusters),
            "track_count": len(result.association.tracks),
            "observation_count": len(result.observations),
            "merged_track_count": association.merged_track_count,
            "temporally_overlapping_cluster_pair_count": (
                association.temporally_overlapping_cluster_pair_count
            ),
            "temporally_overlapping_track_count": association.temporally_overlapping_track_count,
            "hdbscan_repeat_labels_equal": None,
            "hdbscan_repeat_check": "synthetic_only_not_repeated_on_public_scenes",
            "hdbscan": result.clustering.metadata,
            "logical_window_count": len(views),
            "track_age_definition": "last_minus_first_associated_corner_event_ms",
        }
        return StageExecution({
            "frontend": save("frontend", directory, data), "views": views_path,
            "track_ages": track_path, "raw_eq4_observations": raw_eq4_path,
        }, data)

    def colmap_execute_stage(directory: Path) -> StageExecution:
        execution = execute_known_correspondences(
            directory, calibration=scene.calibration, width=scene.width,
            height=scene.height, views=views_from_checkpoint(), command_path=str,
            run_command=_command_runner(colmap_executable),
        )
        data = {
            "pair_count": execution.pair_count, "raw_row_count": execution.raw_row_count,
            "selected_model": asdict(execution.selected),
        }
        marker = save("colmap_execute", directory, {**data, "commands": execution.commands})
        return StageExecution({**execution.outputs(), "execution": marker}, data)

    def colmap_validate_stage(directory: Path) -> StageExecution:
        views = views_from_checkpoint()
        model, verified = validate_known_correspondences(
            work / "03_colmap_execute", selected=selected(), calibration=scene.calibration,
            width=scene.width, height=scene.height, views=views,
        )
        registration = model.summary.registered_image_count
        execution = read("colmap_execute")
        mapping = model.mapping
        data = {
            "logical_window_count": len(views), "registered_window_count": registration,
            "unregistered_window_count": len(views) - registration,
            "registered_window_ratio": registration / len(views),
            "all_pairs_image_pair_count": execution["pair_count"],
            "raw_correspondence_row_count": execution["raw_row_count"],
            "verified_inlier_row_count": verified,
            "reconstructed_point_count": model.summary.point3d_count,
            "mapped_track_count": len(mapping.unique_pairs),
            "split_track_count": len(mapping.split_track_ids),
            "merged_track_count": len(mapping.merged_track_ids),
            "uninitialized_track_count": len(mapping.uninitialized_track_ids),
            "excluded_track_union_count": len(mapping.excluded_track_ids),
        }
        return StageExecution({"colmap": save("colmap", directory, data)}, data)

    def frequency_stage(directory: Path) -> StageExecution:
        frequency = initialize_frequency_fft_raw(load_topspin_scene(scene))
        data = {
            name: getattr(frequency, name)
            for name in (
                "frequency_hz", "peak_bin", "peak_power", "frequency_resolution_hz",
                "zero_positive_power",
            )
        }
        return StageExecution({"frequency": save("frequency", directory, data)}, data)

    def geometry_stage(directory: Path) -> StageExecution:
        model = read_model(views_from_checkpoint())
        freq = read("frequency")["frequency_hz"]
        geometry = fit_orbit_geometry(model.trajectory, freq)
        r0 = initialize_r0(model.trajectory, geometry, freq)
        diagnostics = {
            name: getattr(geometry.plane_diagnostics, name)
            for name in (
                "temporal_total_pair_count", "temporal_eligible_pair_count",
                "temporal_excluded_pair_count", "temporal_max_phase_gap_rad",
            )
        }
        return StageExecution({"geometry": save("geometry", directory, {
            "geometry": geometry, "r0": r0, "diagnostics": diagnostics,
        })}, diagnostics)

    def optimization_stage(directory: Path) -> StageExecution:
        views = views_from_checkpoint()
        model = read_model(views)
        freq = read("frequency")["frequency_hz"]
        geometry = fit_orbit_geometry(model.trajectory, freq)
        r0 = initialize_r0(model.trajectory, geometry, freq)
        prior = read("geometry")
        if canonical_hash((geometry, r0)) != canonical_hash((prior["geometry"], prior["r0"])):
            raise ValueError("orbit initialization changed after checkpoint")
        factors, graph, initial, bindings = build_reference_graph(
            views, model, geometry, r0, freq, scene.calibration,
        )
        if not bindings:
            raise ValueError("no D-009 observations have a unique point initialization")
        result = optimize_orbit_graph_with_diagnostics(graph, initial, bindings)
        reprojection = build_orbit_reprojection_report(
            initial, result.values, bindings, termination=result.termination,
        )
        globals_ = OrbitFactorKeys.conventional(0)
        diagnostics = {
            **asdict(result.diagnostics),
            "signed_radius": result.values.atDouble(globals_.radius),
            "signed_frequency_hz": result.values.atDouble(globals_.frequency_hz),
            "termination": result.termination,
        }
        factor_counts = asdict(factors.diagnostics)
        factor_counts["registered_factor_ratio"] = (
            factors.diagnostics.registered_window_factor_count / result.diagnostics.factor_count
            if result.diagnostics.factor_count else None
        )
        parameter_path = directory / "orbit_and_points.npz"
        np.savez(
            parameter_path, center_w=result.values.atPoint3(globals_.center_w),
            signed_radius=diagnostics["signed_radius"],
            signed_frequency_hz=diagnostics["signed_frequency_hz"],
            R0=result.values.atRot3(globals_.R0).matrix(),
            normal_raw=result.values.atPoint3(globals_.normal_raw),
            u_raw=result.values.atPoint3(globals_.u_raw), t_ref_s=geometry.t_ref_s,
            track_ids=model.mapped_track_ids, point_ids=model.mapped_point_ids,
            initial_points_w=model.mapped_points_w,
            final_points_w=np.asarray([
                result.values.atPoint3(OrbitFactorKeys.conventional(i).point_w)
                for i in range(len(model.mapped_track_ids))
            ], dtype=np.float64).reshape((-1, 3)),
            colmap_registered_view_ids=model.trajectory.view_ids,
            colmap_registered_time_s=model.trajectory.time_s,
            colmap_registered_centers_w=model.trajectory.centers_w,
        )
        outputs = {"parameters": parameter_path}
        try:
            if result.diagnostics.final_nonpositive_depth_count:
                # Keep matched observation keys but report no residuals under
                # the already frozen final cheirality failure.
                outcome = None
            else:
                outcome = (
                    result.termination.failure_code if result.termination is not None
                    else "optimizer_termination_unavailable"
                )
            if outcome:
                comparison_data = {"status": "unavailable", "reason": outcome, "value": None}
            else:
                comparison = build_topspin_reprojection_comparison(
                    model=model, views=views, calibration=scene.calibration,
                    factors=factors, bindings=bindings, optimization=result,
                )
                comparison_data = comparison.metadata()
                comparison_path = directory / "matched_reprojection.npz"
                np.savez(comparison_path, **comparison.arrays())
                outputs["matched_reprojection"] = comparison_path
        except ValueError as error:
            # Fig. 10's common-observation comparison is secondary: a
            # diagnostic inconsistency cannot redefine method success.
            comparison_data = {
                "status": "unavailable", "reason": "matched_diagnostic_invalid",
                "detail": str(error), "value": None,
            }
        data = {
            **diagnostics, "factors": factor_counts, "orbit_reprojection": reprojection,
            "matched_colmap_comparison": comparison_data,
        }
        outputs["optimization"] = save("optimization", directory, data)
        return StageExecution(outputs, diagnostics)

    def scene_stage(directory: Path) -> StageExecution:
        optimization = read("optimization")
        count = optimization["final_nonpositive_depth_count"]
        if count:
            raise FinalNonpositiveDepthError(count, optimization["factor_count"])
        require_reference_lm_termination((optimization["termination"] or {}).get("reason"))
        data = {"unavailable_metrics": UNAVAILABLE}
        return StageExecution({"scene": save("scene_report", directory, data)}, data)

    callbacks = (
        input_stage, diagnostic_frontend or frontend_stage, colmap_execute_stage, colmap_validate_stage,
        frequency_stage, geometry_stage, optimization_stage, scene_stage,
    )

    def wrap(stage: str, callback):
        def execute(directory: Path, _upstream) -> StageExecution:
            _write(work_root / "active_stage.json", {"stage": stage})
            return callback(directory)
        return execute

    stage_config = (
        {"method": "paper_faithful", "frontend": REFERENCE_FRONTEND.as_dict()}
        if diagnostic_identity is None
        else {"method": "metric_scale_diagnostic", "external_frontend": dict(diagnostic_identity)}
    )
    stages = tuple(
        PipelineStage(
            name, stage_config,
            wrap(failure_stage, callback), failure_stage=failure_stage,
        )
        for (name, failure_stage), callback in zip(STAGES, callbacks, strict=True)
    )
    result = run_reference_pipeline(
        stages, work_root=work_root, initial_input_identity=scene.input_identity,
        code_identity=code_identity, dependencies=dependencies,
    )
    completed_stages = {record.stage for record in result.records if record.status == "completed"}
    report_stages = {
        "input": "input", "frontend": "frontend", "colmap": "colmap_validate",
        "frequency": "frequency", "geometry": "geometry", "optimization": "optimization",
    }
    partial = {
        name: ({"status": "available", "value": read(name)} if stage in completed_stages
               else {"status": "unavailable", "reason": "stage_not_completed", "value": None})
        for name, stage in report_stages.items()
    }
    payload = {
        "schema": ("esfo-topspin-scene-v1" if diagnostic_identity is None
                   else "esfo-metric-scale-diagnostic-scene-v1"), "scene": scene.scene_name,
        "status": "completed" if result.completed else "failed",
        "first_failure": result.first_failure, "diagnostics": partial,
        "unavailable_metrics": UNAVAILABLE, "stages": result.records,
        "resumed_stages": result.resumed_stages,
    }
    _write(work_root / "scene_result.json", payload)
    return payload


def _runtime_identity(image_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    # The guarded image must not silently fall back to the Python detector.
    from . import _efast_native

    root = _IN_IMAGE_REPOSITORY
    revision = (root / "git-revision").read_text(encoding="ascii").strip()
    source = (root / "source-sha256").read_text(encoding="ascii").strip()
    if not re.fullmatch(r"[0-9a-f]{40}", revision) or source != source_tree_hash(root):
        raise RuntimeError("worker image source identity mismatch")
    dependencies = dependency_manifest(names=_PACKAGES)
    if (
        dependencies["packages"] != _PACKAGES
        or dependencies["python"]["version"] != "3.10.14"
        or dependencies["platform"]["system"] != "Linux"
    ):
        raise RuntimeError("worker image does not match the frozen runtime")
    binary = file_identity(_COLMAP_EXECUTABLE)
    help_result = subprocess.run(
        [str(_COLMAP_EXECUTABLE), "--help"], capture_output=True, check=True,
    )
    help_text = (help_result.stdout + help_result.stderr).decode("utf-8")
    assert_colmap_version(help_text)
    if (
        binary["sha256"] != _COLMAP_BINARY_SHA256
        or canonical_hash(help_text) != _COLMAP_HELP_SHA256
    ):
        raise RuntimeError("worker COLMAP does not match the Gate D executable")
    dependencies.update({
        "image_id": image_id, "colmap_source_revision": COLMAP_TAG_COMMIT,
        "colmap_binary_sha256": binary["sha256"], "colmap_help_sha256": _COLMAP_HELP_SHA256,
        "efast_implementation": "native-cython",
        "efast_native_binary_sha256": file_identity(Path(_efast_native.__file__))["sha256"],
    })
    return {"git_revision": revision, "source_tree_sha256": source}, dependencies


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=TOPSPIN_SCENES, required=True)
    parser.add_argument("--image-id", required=True)
    args = parser.parse_args()
    if re.fullmatch(r"sha256:[0-9a-f]{64}", args.image_id) is None:
        parser.error("--image-id must be an immutable image sha256")
    assert_topspin_container_memory_limit()
    code, dependencies = _runtime_identity(args.image_id)
    root = Path("/output")
    if (root / "scene_result.json").exists():
        raise ValueError("a terminal scene result already exists")
    _write(root / "active_stage.json", {"stage": "input"})
    try:
        scene = inspect_topspin_scene(Path("/input/raw"), Path("/input/archives"), args.scene)
    except (OSError, ValueError) as error:
        _write(root / "scene_result.json", {
            "schema": "esfo-topspin-scene-v1", "scene": args.scene, "status": "failed",
            "first_failure": classify_scene_failure(error, stage="input"),
            "diagnostics": {}, "stages": [], "unavailable_metrics": UNAVAILABLE,
        })
        return
    run_topspin_worker(
        scene, root, code_identity=code, dependencies=dependencies,
        colmap_executable=_COLMAP_EXECUTABLE,
    )


if __name__ == "__main__":
    main()
