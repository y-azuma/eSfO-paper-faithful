#!/usr/bin/env python3
"""Focused synthetic evidence for calib.txt → fixed undistortion → real COLMAP."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from esfo.colmap import Calibration, build_undistorted_views, load_calibration
from esfo.provenance import atomic_write_json, code_identity, dependency_manifest, file_identity
from esfo.tracks import TrackObservation
from run_colmap_synthetic_integration import (
    EMPTY_VIEW_INDEX, MAX_OPENCV_ROUNDTRIP_ERROR_PX, build_fixture, run_once,
)
from run_gate_d_synthetic import SIDECAR_IMAGE, _collect_sidecar_identity


CALIBRATION_TEXT = "400 405 320 240 0.08 -0.03 0.002 -0.0015 0.006\n"


def distorted_observations(views, calibration: Calibration) -> tuple[TrackObservation, ...]:
    observations = []
    focal = np.asarray([calibration.fx, calibration.fy])
    principal = np.asarray([calibration.cx, calibration.cy])
    zero = np.zeros(3)
    for view in views:
        xy = view.keypoints_xy
        if not len(xy):
            continue
        rays = np.column_stack(((xy - principal) / focal, np.ones(len(xy))))
        pixels, _ = cv2.projectPoints(
            rays, zero, zero, calibration.camera_matrix, calibration.distortion,
        )
        observations.extend(
            TrackObservation(
                int(track), view.window_index, view.time_ms, float(x), float(y), 1,
            )
            for track, (x, y) in zip(view.track_ids, pixels.reshape(-1, 2), strict=True)
        )
    return tuple(observations)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.work_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise ValueError("work root must be fresh")
    repository = Path(__file__).resolve().parents[1]
    identity = code_identity(repository)
    if identity["git_dirty"] is not False or not identity["git_revision"]:
        raise RuntimeError("focused evidence requires a clean Git commit")
    sidecar = _collect_sidecar_identity(SIDECAR_IMAGE)
    fixture = build_fixture()
    path = root / "calib.txt"
    path.write_text(CALIBRATION_TEXT, encoding="ascii")
    calibration = load_calibration(path)
    distorted = distorted_observations(fixture.views, calibration)
    corrected = build_undistorted_views(
        distorted, max_window_index=EMPTY_VIEW_INDEX, calibration=calibration,
    )
    for before, after in zip(fixture.views, corrected, strict=True):
        if not np.array_equal(before.track_ids, after.track_ids):
            raise RuntimeError("undistortion changed track membership")
    maximum_delta = max(
        float(np.max(np.abs(before.keypoints_xy - after.keypoints_xy)))
        for before, after in zip(fixture.views, corrected, strict=True)
        if len(before.track_ids)
    )
    if maximum_delta > MAX_OPENCV_ROUNDTRIP_ERROR_PX:
        raise RuntimeError("corrected pixels exceed the existing synthetic tolerance")
    result = run_once(
        image=sidecar["image_id"], work_root=root, run_index=1,
        fixture=replace(fixture, calibration=calibration, views=corrected),
    )
    atomic_write_json(root / "manifest.json", {
        "schema": "esfo-gate-d-distortion-evidence-v1",
        "status": "passed", "public_data_used": False, "code_identity": identity,
        "base_fixture_hash": fixture.fixture_hash, "calibration": calibration,
        "calibration_file": file_identity(path), "runner": file_identity(__file__),
        "maximum_undistorted_pixel_delta": maximum_delta, "colmap": result,
        "sidecar": {key: sidecar[key] for key in (
            "image_id", "colmap_version", "colmap_tag_commit", "colmap_binary_sha256",
        )},
        "dependencies": dependency_manifest(names=("numpy", "opencv-python-headless")),
    })


if __name__ == "__main__":
    main()
