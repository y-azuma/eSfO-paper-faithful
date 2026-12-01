"""E1: verify the real Gate E worker on frozen distorted synthetic raw events.

Prepare on a development host, then execute in the same bounded, immutable
Linux CPU image as Gate E with the prepared input mounted read-only. This
does not access TOPSPIN or manufacture a Zenodo acquisition record.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import csv
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any

import numpy as np

from esfo import topspin_worker
from esfo.colmap import Calibration, load_calibration, undistort_points
from esfo.data import EventSequence
from esfo.provenance import atomic_write_json, canonical_hash, file_identity
from esfo.topspin_input import VerifiedTopspinScene, load_topspin_scene
from esfo.topspin_supervisor import assert_topspin_container_memory_limit


PROFILE = "gate-e-distorted-raw-v1"
# The distorted lattice reaches y=476; reserve a fixed two-row sensor
# extension so the fixture retains the same eFAST border safety margin.
WIDTH, HEIGHT = 640, 482
CALIBRATION = Calibration(400.0, 400.0, 320.0, 240.0, 0.006, 0.0, 0.0, 0.0, 0.0)
EVENT_COUNT = 414_721
EVENTS_INTEGER_SHA256 = "add663b63195dc7004094b1448d17e370466f4b517d1e272a70ace1a9e094d97"
LATTICE_INTEGER_SHA256 = "60f2b623f7dbebf3f01cf532a74a8a58ff2e875c085b9fe88be81664f3dbfff1"
EVENTS_CSV_SHA256 = "acb3eb5407af058b933d25b729970a83b5a6992b15dfea90510daf2c4ec86aae"
FIXTURE_SCHEMA = "esfo-gate-e-distorted-synthetic-input-v1"
EVIDENCE_SCHEMA = "esfo-gate-e-distorted-synthetic-evidence-v1"
FILES = ("events.csv", "calib.txt", "meta.json", "events.npz", "center_lattice.npy")
_INTEGER = re.compile(r"[+-]?[0-9]+")


def _identity(path: Path) -> dict[str, Any]:
    identity = file_identity(path)
    return {key: identity[key] for key in ("sha256", "size_bytes")}


def _object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} must be a JSON object")
    return value


def _integer_identity(array: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(array, dtype="<i8", order="C").tobytes()).hexdigest()


def convert_synthetic_csv(directory: Path) -> int:
    """Convert a headerless TOPSPIN-format t,x,y,p CSV without reordering.

    This is a fixture adapter, not an alternative public acquisition path.
    It preserves signed int64 microseconds, int16 source pixels, uint8
    polarities, and equal-timestamp row order; no floats or clipping.
    """
    calibration = load_calibration(directory / "calib.txt")
    if not np.any(calibration.distortion):
        raise ValueError("the synthetic distortion fixture needs nonzero calibration")
    meta = _object(directory / "meta.json")
    frame = meta["event-camera"]["frame"]
    width, height = frame["width"], frame["height"]
    rows = []
    with (directory / "events.csv").open(encoding="ascii", newline="") as stream:
        for line, row in enumerate(csv.reader(stream, strict=True), 1):
            if len(row) != 4 or any(_INTEGER.fullmatch(field) is None for field in row):
                raise ValueError(f"events.csv row {line}: expected integer t,x,y,p")
            t, x, y, p = (int(field) for field in row)
            if not (
                -(2**63) <= t < 2**63 and 0 <= x < 2**15
                and 0 <= y < 2**15 and p in (0, 1)
            ):
                raise ValueError(f"events.csv row {line}: value cannot be represented losslessly")
            if rows and t < rows[-1][0]:
                raise ValueError(f"events.csv row {line}: timestamps must be sorted")
            rows.append((t, x, y, p))
    if not rows or rows[-1][0] - rows[0][0] >= 2**63:
        raise ValueError("events.csv is empty or exceeds the int64 timestamp span")
    dense = np.asarray(rows, dtype=np.int64)
    event_sequence = EventSequence.from_arrays(*dense.T, width=width, height=height)
    with (directory / "events.npz").open("xb") as stream:
        np.savez(
            stream, t=event_sequence.t_us, x=event_sequence.x.astype(np.int16),
            y=event_sequence.y.astype(np.int16), p=event_sequence.p,
        )
    return len(event_sequence)


def build_fixture() -> tuple[np.ndarray, np.ndarray]:
    # The only shared dependency is D-013's already frozen geometric recipe.
    # We do not edit it or present E1 as another D-013 run.
    from esfo.efast import CIRCLE3, CIRCLE4
    from scripts import run_gate_d_synthetic as canonical

    point_w = canonical._canonical_points()
    phases = canonical.CANONICAL_PHASE_COUNT
    angle = 2.0 * math.pi * np.arange(phases) / phases
    centers = np.column_stack((
        canonical.ORBIT_RADIUS * np.cos(angle),
        canonical.ORBIT_RADIUS * np.sin(angle),
        np.full(phases, canonical.CAMERA_Z),
    ))
    rotations = np.stack([canonical._look_at_rotation(center) for center in centers])
    points_c = np.einsum("nij,npj->npi", rotations, point_w - centers[:, None, :])
    normalized = points_c[:, :, :2] / points_c[:, :, 2, None]
    # One nonzero Brown-Conrady coefficient, applied BEFORE pixel rounding.
    # Other coefficients are exactly zero; this is cv2.projectPoints' model
    # for this calibration, not a post-hoc transformation of observations.
    radial = 1.0 + CALIBRATION.k1 * np.sum(normalized**2, axis=2)
    lattice = np.rint(
        normalized * radial[:, :, None] * [CALIBRATION.fx, CALIBRATION.fy]
        + [CALIBRATION.cx, CALIBRATION.cy],
    ).astype(np.int64)
    if np.any(points_c[:, :, 2] <= 0) or np.any(lattice < 5) or np.any(
        lattice > np.asarray([WIDTH - 5, HEIGHT - 5]),
    ):
        raise RuntimeError("distorted fixture projection lacks an eFAST ring margin")
    rows: list[tuple[int, int, int, int]] = []
    for phase, centers_xy in enumerate(lattice):
        base_t = phase * canonical.PHASE_PERIOD_US + 1_000
        for point_index, (x, y) in enumerate(centers_xy):
            polarity = point_index & 1
            for offset, (dx, dy) in enumerate(CIRCLE3[:3]):
                rows.append((base_t + offset, int(x + dx), int(y + dy), polarity))
            for offset, (dx, dy) in enumerate(CIRCLE4[:4]):
                rows.append((base_t + 10 + offset, int(x + dx), int(y + dy), polarity))
            for pulse in range(canonical.PULSES_PER_PHASE):
                t = base_t + 20 + pulse * canonical.CANONICAL_CENTER_CADENCE_US
                rows.append((t, int(x), int(y), polarity))
    rows.append((phases * canonical.PHASE_PERIOD_US + 1, 5, 5, 0))
    data = np.asarray(rows, dtype=np.int64)
    if len(data) != EVENT_COUNT:
        raise RuntimeError("distorted fixture event count changed")
    # Equal timestamps retain generation order; the adapter does not sort.
    data = data[np.argsort(data[:, 0], kind="stable")]
    if (_integer_identity(data) != EVENTS_INTEGER_SHA256
            or _integer_identity(lattice) != LATTICE_INTEGER_SHA256):
        raise RuntimeError("frozen distorted integer event/lattice identity changed")
    return data, lattice


def prepare_fixture(directory: Path) -> dict[str, Any]:
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise ValueError("synthetic fixture root must be empty")
    events, lattice = build_fixture()
    np.savetxt(directory / "events.csv", events, fmt="%d", delimiter=",")
    parameters = [*CALIBRATION.pinhole_parameters, *CALIBRATION.distortion]
    (directory / "calib.txt").write_text(
        " ".join(format(value, ".17g") for value in parameters) + "\n", encoding="ascii",
    )
    atomic_write_json(directory / "meta.json", {
        "event-camera": {"frame": {"width": WIDTH, "height": HEIGHT}},
        "source": "synthetic_only",
    })
    np.save(directory / "center_lattice.npy", lattice, allow_pickle=False)
    if convert_synthetic_csv(directory) != EVENT_COUNT:
        raise RuntimeError("fixture CSV conversion changed event count")
    with np.load(directory / "events.npz", allow_pickle=False) as decoded:
        if any(not np.array_equal(decoded[key], events[:, i])
               for i, key in enumerate(("t", "x", "y", "p"))):
            raise RuntimeError("fixture CSV conversion changed value or row order")
    files = {name: _identity(directory / name) for name in FILES}
    if files["events.csv"]["sha256"] != EVENTS_CSV_SHA256:
        raise RuntimeError("frozen CSV serialization changed")
    manifest = {
        "schema": FIXTURE_SCHEMA, "profile": PROFILE, "public_data_used": False,
        "timestamp_unit": "us", "event_count": EVENT_COUNT,
        "width": WIDTH, "height": HEIGHT, "calibration": asdict(CALIBRATION),
        "source": "separate_synthetic_fixture_no_zenodo_provenance",
        "events_integer_sha256": EVENTS_INTEGER_SHA256,
        "lattice_integer_sha256": LATTICE_INTEGER_SHA256,
        "input_files": files,
    }
    atomic_write_json(directory / "fixture.json", manifest)
    return manifest


def verified_fixture(directory: Path) -> VerifiedTopspinScene:
    manifest = _object(directory / "fixture.json")
    expected = {
        "schema": FIXTURE_SCHEMA, "profile": PROFILE, "public_data_used": False,
        "timestamp_unit": "us", "event_count": EVENT_COUNT,
        "width": WIDTH, "height": HEIGHT, "calibration": asdict(CALIBRATION),
        "source": "separate_synthetic_fixture_no_zenodo_provenance",
        "events_integer_sha256": EVENTS_INTEGER_SHA256,
        "lattice_integer_sha256": LATTICE_INTEGER_SHA256,
    }
    files = manifest.pop("input_files", None)
    if manifest != expected or not isinstance(files, dict) or set(files) != set(FILES):
        raise ValueError("unexpected distorted synthetic fixture identity")
    if any(_identity(directory / name) != files[name] for name in FILES):
        raise ValueError("distorted synthetic fixture file hash changed")
    if files["events.csv"]["sha256"] != EVENTS_CSV_SHA256:
        raise ValueError("unexpected frozen distorted event CSV")
    calibration = load_calibration(directory / "calib.txt")
    frame = _object(directory / "meta.json")["event-camera"]["frame"]
    if calibration != CALIBRATION or frame != {"width": WIDTH, "height": HEIGHT}:
        raise ValueError("distorted synthetic calibration or sensor changed")
    # The production event decoder receives the exact same typed/hashed
    # contract, but synthetic identity never purports to be a Zenodo audit.
    identity = {
        **manifest, "fixture_manifest": _identity(directory / "fixture.json"),
        "converted_files": {name: files[name] for name in ("events.npz", "calib.txt", "meta.json")},
    }
    scene = VerifiedTopspinScene(
        PROFILE, WIDTH, HEIGHT, calibration, EVENT_COUNT,
        directory / "events.npz", json.dumps(identity, sort_keys=True),
    )
    events = load_topspin_scene(scene)
    lattice = np.load(directory / "center_lattice.npy", allow_pickle=False)
    if (
        _integer_identity(np.column_stack((events.t_us, events.x, events.y, events.p)))
        != EVENTS_INTEGER_SHA256
        or lattice.shape != (128, 120, 2)
        or lattice.dtype.kind not in "iu"
        or _integer_identity(lattice) != LATTICE_INTEGER_SHA256
    ):
        raise ValueError("converted event/lattice arrays differ from the frozen synthetic fixture")
    return scene


def verify_material_undistortion(fixture_root: Path, output_root: Path) -> dict[str, Any]:
    # Used only after worker completion; the lattice is never an algorithm
    # input. Window k contains the phase-k pulses (first phase timestamp 1 ms).
    raw_centers = np.load(fixture_root / "center_lattice.npy", allow_pickle=False)
    views = topspin_worker._read_views(output_root / "work" / "02_frontend" / "views.npz")
    count = 0
    max_shift = 0.0
    for view in views:
        raw = raw_centers[view.window_index].astype(np.float64)
        corrected = undistort_points(raw, CALIBRATION)
        shift = np.linalg.norm(raw - corrected, axis=1)
        matching = np.any(
            np.all(np.abs(view.keypoints_xy[:, None] - corrected[None, :]) <= 1e-10, axis=2),
            axis=0,
        )
        matched_shifts = shift[matching]
        count += int(np.count_nonzero(matched_shifts >= 0.05))
        max_shift = max(max_shift, float(np.max(matched_shifts, initial=0.0)))
    return {
        "status": "passed" if count > 0 and max_shift >= 0.10 else "failed",
        "observed_lattice_centers_corrected_by_at_least_0_05_px": count,
        "maximum_observed_undistortion_shift_px": max_shift,
        "scope": "post_hoc_check_of_durable_frontend_outputs_synthetic_only",
    }


def execute_fixture(fixture_root: Path, output_root: Path, image_id: str) -> dict[str, Any]:
    if re.fullmatch(r"sha256:[0-9a-f]{64}", image_id) is None:
        raise ValueError("--image-id must be an immutable image sha256")
    assert_topspin_container_memory_limit()
    code, dependencies = topspin_worker._runtime_identity(image_id)
    scene = verified_fixture(fixture_root)
    code["fixture_harness"] = _identity(Path(__file__))
    result = topspin_worker.run_topspin_worker(
        scene, output_root, code_identity=code, dependencies=dependencies,
        colmap_executable=topspin_worker._COLMAP_EXECUTABLE,
    )
    expected_names = [name for name, _ in topspin_worker.STAGES]
    completed = [record.stage for record in result["stages"] if record.status == "completed"]
    correction = (
        verify_material_undistortion(fixture_root, output_root)
        if "frontend" in completed else {"status": "unavailable", "reason": "frontend_failed"}
    )
    evidence = {
        "schema": EVIDENCE_SCHEMA, "public_data_used": False, "profile": PROFILE,
        "status": (
            "passed" if result["status"] == "completed" and completed == expected_names
            and correction["status"] == "passed" else "failed"
        ),
        "fixture": _identity(fixture_root / "fixture.json"),
        "scene_result": _identity(output_root / "scene_result.json"),
        "fixture_semantic_sha256": canonical_hash(scene.input_identity),
        "code": code, "dependencies": dependencies,
        "material_undistortion": correction, "completed_stages": completed,
        "first_failure": result["first_failure"],
    }
    atomic_write_json(output_root / "distorted_fixture_evidence.json", evidence)
    return evidence


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--fixture-root", required=True, type=Path)
    execute = commands.add_parser("execute")
    execute.add_argument("--fixture-root", type=Path, default=Path("/input/raw"))
    execute.add_argument("--output-root", type=Path, default=Path("/output"))
    execute.add_argument("--image-id", required=True)
    arguments = parser.parse_args()
    if arguments.action == "prepare":
        print(json.dumps(prepare_fixture(arguments.fixture_root), sort_keys=True))
    else:
        result = execute_fixture(
            arguments.fixture_root, arguments.output_root, arguments.image_id,
        )
        if result["status"] != "passed":
            raise SystemExit(1)


if __name__ == "__main__":
    main()
