"""Read-only E1 negative control and downstream coordinate audit; no LM rerun."""

from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import asdict
import json
from pathlib import Path
import sqlite3

import numpy as np

from esfo.colmap import ModelSummary, extract_text_model, undistort_points
from esfo.geometry import fit_orbit_geometry, initialize_r0
from esfo.provenance import file_identity
from esfo.reference_graph import build_reference_graph
from esfo.topspin_worker import _read_views
from scripts.run_topspin_distorted_fixture import CALIBRATION, verified_fixture


def classify_keypoints(views, raw_centers):
    """Partition every keypoint by lattice match, reporting overlap separately."""
    tolerance, material_shift = 1e-10, 0.05
    counts = dict.fromkeys((
        "corrected_only", "raw_only", "both", "neither", "material_corrected",
        "material_raw", "material_raw_only",
    ), 0)
    max_shift = 0.0
    for view in views:
        raw = np.asarray(raw_centers[view.window_index], dtype=np.float64)
        corrected = undistort_points(raw, CALIBRATION)
        shifts = np.linalg.norm(raw - corrected, axis=1)
        xy = view.keypoints_xy[:, None, :]
        correction = np.all(np.abs(xy - corrected[None, :, :]) <= tolerance, axis=2)
        original = np.all(np.abs(xy - raw[None, :, :]) <= tolerance, axis=2)
        cc, rr = np.any(correction, axis=1), np.any(original, axis=1)
        material = shifts >= material_shift
        mc, mr = np.any(correction[:, material], axis=1), np.any(original[:, material], axis=1)
        for key, indicators in zip(counts, (
            cc & ~rr, rr & ~cc, cc & rr, ~cc & ~rr, mc, mr, mr & ~cc,
        ), strict=True):
            counts[key] += int(np.count_nonzero(indicators))
        max_shift = max(max_shift, float(np.max(shifts[np.any(correction, axis=0)], initial=0)))
    return {
        **counts, "total": sum(counts[key] for key in ("corrected_only", "raw_only", "both", "neither")),
        "max_matched_correction_px": max_shift, "coordinate_atol_px": tolerance,
        "material_shift_threshold_px": material_shift,
    }


def verify_colmap_keypoints(database: Path, views) -> int:
    # Container is finished; read the original DB without modifying it.
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        rows = conn.execute("SELECT image_id, rows, cols, data FROM keypoints ORDER BY image_id")
        count = 0
        for row, view in zip(rows, views, strict=True):
            iid, nrows, cols, data = row
            expected = np.asarray(view.keypoints_xy, dtype="<f4", order="C")
            if (iid != view.image_id or (nrows, cols) != expected.shape
                    or data != expected.tobytes(order="C")):
                raise ValueError(f"SQLite feature coordinates differ for image {iid}")
            count += nrows
    return count


def audit(fixture_root: Path, worker_root: Path) -> dict:
    def load(path):
        return json.loads(path.read_text(encoding="utf-8"))

    verified = verified_fixture(fixture_root)
    evidence = load(worker_root / "distorted_fixture_evidence.json")
    scene_path = worker_root / "scene_result.json"
    scene = load(scene_path)
    if (evidence["status"] != "passed" or evidence["public_data_used"] is not False
            or evidence["profile"] != verified.scene_name or scene["status"] != "completed"
            or evidence["fixture"]["sha256"] != file_identity(fixture_root / "fixture.json")["sha256"]
            or evidence["scene_result"]["sha256"] != file_identity(scene_path)["sha256"]):
        raise ValueError("audit requires a completed synthetic E1 worker run")
    stage = {record["stage"]: record for record in scene["stages"]}
    source_hashes = {}

    def output(name, label, relative):
        record = stage[name]
        path = worker_root / relative
        actual = file_identity(path)
        expected = record["output_files"][label]
        if record["status"] != "completed" or any(
            actual[key] != expected[key] for key in ("sha256", "size_bytes")
        ):
            raise ValueError(f"worker output changed since {name}: {label}")
        source_hashes[label] = actual["sha256"]
        return path

    views = _read_views(output("frontend", "views", "work/02_frontend/views.npz"))
    lattice = np.load(fixture_root / "center_lattice.npy", allow_pickle=False)
    classification = classify_keypoints(views, lattice)
    colmap_root = "work/03_colmap_execute"
    database = output("colmap_execute", "database", f"{colmap_root}/database.db")
    database_count = verify_colmap_keypoints(database, views)
    execution = load(output("colmap_execute", "execution", f"{colmap_root}/execution.json"))
    model = ModelSummary(**execution["selected_model"])
    model_path = f"{colmap_root}/models_txt/{model.directory_id}"
    for label in ("cameras", "images", "points3D"):
        output("colmap_execute", label + "_txt", f"{model_path}/{label}.txt")
    extracted = extract_text_model(
        worker_root / model_path, summary=model, views=views, calibration=verified.calibration,
        width=verified.width, height=verified.height,
    )
    frequency = scene["diagnostics"]["frequency"]["value"]["frequency_hz"]
    geometry = fit_orbit_geometry(extracted.trajectory, frequency)
    r0 = initialize_r0(extracted.trajectory, geometry, frequency)
    factors, _, _, bindings = build_reference_graph(
        views, extracted, geometry, r0, frequency, verified.calibration,
    )
    recorded = scene["diagnostics"]["optimization"]["value"]
    replayed = asdict(factors.diagnostics)
    if (len(bindings) != recorded["factor_count"] or any(
        recorded["factors"][key] != value for key, value in replayed.items()
    )):
        raise ValueError("replayed D-009 factor denominators differ from completed run")
    by_image_track = {
        (view.image_id, int(track_id)): (i, view)
        for view in views for i, track_id in enumerate(view.track_ids)
    }
    matched = {}
    for observation, binding in zip(factors.observations, bindings, strict=True):
        index, view = by_image_track[observation.image_id, observation.track_id]
        xy = view.keypoints_xy[index]
        if not np.array_equal(observation.observed_xy, xy) or not np.array_equal(
            binding.measurement.observed_xy, xy,
        ):
            raise ValueError("replayed D-009 coordinate differs from views.npz")
        if observation.retained_in_colmap_point_track:
            key = (observation.track_id, observation.point_id, observation.image_id,
                   observation.window_index, index)
            matched[key] = xy
    comparison = output("optimization", "matched_reprojection", "work/07_optimization/matched_reprojection.npz")
    with np.load(comparison, allow_pickle=False) as contents:
        keys, coordinates = contents["keys"], contents["observed_xy"]
    if not len(keys) or coordinates.dtype != np.float64 or keys.dtype != np.int64:
        raise ValueError("missing or invalid durable comparison coordinates")
    if set(map(tuple, keys)) != matched.keys() or len(keys) != len(matched) or not np.array_equal(
        coordinates, np.stack([matched[tuple(row)] for row in keys]),
    ):
        raise ValueError("durable optimization comparison coordinates differ from views.npz")
    passed = (classification["material_corrected"] > 0 and classification["material_raw"] == 0
              and classification["max_matched_correction_px"] >= 0.10
              and database_count == classification["total"])
    return {
        "schema": "esfo-e1-posthoc-coordinate-audit-v1", "status": "passed" if passed else "failed",
        "public_data_used": False, "views": len(views), "lattice_classification": classification,
        "sqlite_float32_byte_identical_keypoints": database_count,
        "durable_matched_optimization_observations_identical_to_views": len(keys),
        "d009_graph_replay_observation_and_binding_coordinates_identical_to_views": len(bindings),
        "d009_nonmatched_optimization_observations_not_persisted": len(bindings) - len(keys),
        "lm_or_colmap_reexecuted": False, "worker_output_sha256": source_hashes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-root", type=Path, required=True)
    parser.add_argument("--worker-root", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.fixture_root, args.worker_root)
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
    if result["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
