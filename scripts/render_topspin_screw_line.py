"""Draw the Fig. 11-style projected axis from an existing verified TOPSPIN run."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from esfo.colmap import Calibration, undistort_points
from esfo.data import EventSequence
from esfo.provenance import atomic_write_json, canonical_hash, file_identity
from esfo.screw_line import ScrewLine, project_screw_line
from esfo.topspin_input import TOPSPIN_SCENES, inspect_topspin_scene, load_topspin_scene
from scripts.report_topspin_review import _checkpoints, _regular, _verified_stage_output, _without_paths
from scripts.run_topspin import _finalize_scene, _read_object, summarize_ledger


def render_event_overlay(
    events: EventSequence, calibration: Calibration, axis: ScrewLine,
) -> tuple[bytes, dict]:
    """Encode a qualitative PNG; rendering choices are not paper parameters."""
    import cv2

    if axis.status != "available" or axis.endpoints_xy is None:
        raise ValueError("a visible screw line is required")
    if not len(events):
        raise ValueError("a nonempty event recording is required")
    width, height = events.width, events.height
    # Identical raw pixel centers undergo the same Eq. (4) coordinate mapping.
    # Aggregate before mapping to avoid rectifying millions of duplicates.
    coords = np.asarray(events.y, dtype=np.int64) * width + events.x
    counts = np.bincount(coords, minlength=width * height)
    occupied = np.flatnonzero(counts)
    xy = np.column_stack((occupied % width, occupied // width))
    corrected = np.rint(undistort_points(xy, calibration, cv2_module=cv2))
    keep = ((corrected[:, 0] >= 0) & (corrected[:, 0] < width)
            & (corrected[:, 1] >= 0) & (corrected[:, 1] < height))
    cols, rows = corrected[keep].astype(np.int64).T
    rectified = np.zeros((height, width), dtype=np.int64)
    np.add.at(rectified, (rows, cols), counts[occupied[keep]])
    gray = np.log1p(rectified)
    peak = float(gray.max())
    if peak:
        gray *= 255.0 / peak
    bgr = cv2.cvtColor(np.rint(gray).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    shift = 4
    endpoints = [tuple(int(round(x * (1 << shift))) for x in xy) for xy in axis.endpoints_xy]
    cv2.line(bgr, *endpoints, (0, 0, 255), 1, cv2.LINE_AA, shift)
    success, encoded = cv2.imencode(".png", bgr)
    if not success:
        raise OSError("OpenCV could not encode the screw-line PNG")
    return encoded.tobytes(), {
        "raster": "undistort_points_fixed_K_round_half_to_even_count_log1p_scale_max",
        "events_outside_canvas_after_rounding": int(counts[occupied[~keep]].sum()),
        "opencv_version": str(cv2.__version__),
    }


def render_saved_scene(
    run_root: Path, scene_name: str, raw_root: Path, archive_root: Path, output_dir: Path,
) -> dict:
    """Read the existing ledger and artifacts without rerunning reconstruction."""
    root = run_root.resolve(strict=True)
    destination = output_dir.resolve()
    if any(destination.is_relative_to(path) or path.is_relative_to(destination)
           for path in (root, raw_root.resolve(), archive_root.resolve())):
        raise ValueError("output directory must be separate from the run and data roots")
    if destination.exists() or output_dir.is_symlink():
        raise FileExistsError(f"output directory is not fresh: {destination}")

    ledger_path, summary_path = (_regular(root / name) for name in ("ledger.json", "summary.json"))
    ledger, summary = _read_object(ledger_path), _read_object(summary_path)
    if not summary.get("terminal") or canonical_hash(summarize_ledger(ledger)) != canonical_hash(summary):
        raise ValueError("an internally consistent terminal batch is required")
    row = summary["scenes"].get(scene_name)
    if row is None:
        raise ValueError("scene is not in this batch")
    if row["blocks_next_scene"] is not False:
        raise ValueError("scene container cleanup is unconfirmed")
    directory = _regular(root / "scenes" / scene_name)
    base = {
        "schema": "esfo-screw-line-diagnostic-v1",
        "scope": "qualitative_fig11_style_not_axis_accuracy",
        "scene": scene_name, "batch_scope": summary["scope"],
        "summary": _without_paths(file_identity(summary_path)),
        "code_identity": summary["code_identity"], "image_id": summary["image_id"],
    }
    actual = _finalize_scene(scene_name, directory, summary)
    if _without_paths(actual) != _without_paths(row):
        raise ValueError("verified scene outcome differs from the batch ledger")
    png = None
    if row["status"] != "completed":
        base.update(status="unavailable", reason="no_verified_successful_reconstruction", image=None)
    else:
        worker = _regular(directory / "worker")
        stages = _checkpoints(worker, row, summary)
        scene = inspect_topspin_scene(raw_root, archive_root, scene_name)
        if canonical_hash(stages["input"]["input_identity"]) != canonical_hash(scene.input_identity):
            raise ValueError("supplied event recording differs from the existing reconstruction input")
        params, identity = _verified_stage_output(
            worker, "work/07_optimization/orbit_and_points.npz", stages["optimization"], "parameters",
        )
        with np.load(params, allow_pickle=False) as arrays:
            axis = project_screw_line(scene.calibration.camera_matrix, arrays["R0"],
                                      arrays["signed_radius"].item(), width=scene.width, height=scene.height)
        base.update(**asdict(axis), parameters=identity, image=None,
                    coordinate_frame="fixed_K_undistorted_pixel_centers",
                    data_identity=scene.input_identity)
        if axis.status == "available":
            events = load_topspin_scene(scene)
            png, raster_metadata = render_event_overlay(events, scene.calibration, axis)
            base["background"] = {
                "interval": "complete_verified_recording", "event_count": len(events),
                "first_t_us": int(events.t_us[0]), "last_t_us": int(events.t_us[-1]),
                "polarity": "count_both_together", **raster_metadata,
            }
    destination.mkdir(mode=0o700)
    if png is not None:
        output = destination / "screw_line.png"
        output.write_bytes(png)
        base["image"] = {"filename": output.name, **_without_paths(file_identity(output))}
    atomic_write_json(destination / "screw_line.json", base)
    return base


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("run-root", "raw-root", "archive-root", "output-dir"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--scene", dest="scene_name", choices=TOPSPIN_SCENES, required=True)
    try:
        result = render_saved_scene(**vars(parser.parse_args()))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(2, f"eSfO screw-line report: {error}\n")
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
