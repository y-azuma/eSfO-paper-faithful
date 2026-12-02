"""Emit a read-only, path-free report of the fixed TOPSPIN review or Figure 7 diagnostic."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3
import struct
from typing import Any

import numpy as np

from esfo.colmap import (
    MAX_IMAGE_ID, OPENCV_VERSION, _DEGENERATE_TWO_VIEW_CONFIG, _POSITIVE_TWO_VIEW_CONFIGS,
    _TWO_VIEW_MIN_NUM_INLIERS, Calibration, image_ids_to_pair_id, undistort_points,
)
from esfo.config import REFERENCE_FRONTEND
from esfo.evaluation import summarize_residuals
from esfo.provenance import canonical_hash, file_identity
from esfo.stages import STAGE_CHECKPOINT_SCHEMA, STAGE_RECORD_SCHEMA, make_stage_fingerprint
from esfo.topspin_reprojection import KEY_COLUMNS, SCOPE
from scripts.run_topspin import _STAGES, _checkpoint_path, _finalize_scene, _read_object, summarize_ledger


_REPORT_SCHEMA_BASES = {
    "review": "esfo-topspin-review-report",
    "figure7": "esfo-topspin-figure7-report",
}
_REPORT_SCHEMA_VERSIONS = (1, 2)


def _without_paths(value: Any) -> Any:
    """Ignore relocatable absolute paths in file-identity dictionaries only."""
    if isinstance(value, dict):
        is_identity = {"path", "sha256", "size_bytes"}.issubset(value)
        return {key: _without_paths(item) for key, item in value.items()
                if not (is_identity and key == "path")}
    if isinstance(value, list):
        return [_without_paths(item) for item in value]
    return value


def _regular(path: Path) -> Path:
    if path.resolve() != path:
        raise ValueError("symlink in review artifacts")
    return path


def _verified(path: Path, expected: dict[str, Any]) -> dict[str, Any]:
    identity = _without_paths(file_identity(_regular(path)))
    if identity != _without_paths(expected):
        raise ValueError(f"recorded file identity differs for {path.name}")
    return identity


def _token(value: Any) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", value):
        raise ValueError("invalid path-free diagnostic label")
    return value


def _checkpoints(worker: Path, row: dict[str, Any], plan: dict[str, Any]) -> dict[str, Any]:
    result = {}
    upstream = None
    for number, item in enumerate(row["stage_checkpoints"], start=1):
        stage = item["stage"]
        if number > len(_STAGES) or stage != _STAGES[number - 1]:
            raise ValueError("review checkpoints do not form a stage prefix")
        path = _checkpoint_path(worker, number, stage)
        identity = _verified(path, item["artifact"])
        packet = _read_object(path)
        record = packet["record"]
        code, deps = record["code_identity"], record["dependencies"]
        fingerprint = make_stage_fingerprint(
            stage=stage, config=record["config"], input_identity=record["input_identity"],
            code_identity=code, dependencies=deps,
        )
        if (packet["schema"] != STAGE_CHECKPOINT_SCHEMA or record["schema"] != STAGE_RECORD_SCHEMA
                or stage != record["stage"] or packet["record_sha256"] != canonical_hash(record)
                or fingerprint != packet["fingerprint"] or fingerprint != record["fingerprint"]
                or record["upstream_record_sha256"] != (upstream or {}).get("sha256")
                or (upstream is not None and _without_paths(
                    record["input_identity"]["upstream_checkpoint"],
                ) != upstream)
                or any(code[key] != plan["code_identity"][key]
                       for key in ("git_revision", "source_tree_sha256"))
                or deps["image_id"] != plan["image_id"]):
            raise ValueError(f"invalid stage chain for {stage}")
        upstream = identity
        if record["status"] == "completed":
            if record["failure"] is not None:
                raise ValueError(f"completed stage carries a failure for {stage}")
            result[stage] = record
        elif (record["status"] != "failed" or number != len(row["stage_checkpoints"])
              or not isinstance(record["failure"], dict)):
            raise ValueError(f"invalid stage status for {stage}")
    return result


def _verified_stage_output(worker: Path, relative: str, record: dict[str, Any], key: str) -> tuple[Path, dict]:
    artifact = record["output_files"][key]
    path = worker / relative
    if artifact["path"] != f"/output/{relative}":
        raise ValueError(f"unexpected in-container location for {key}")
    return path, _verified(path, artifact)


def _unavailable(reason: str) -> dict[str, Any]:
    return {"status": "unavailable", "reason": reason, "value": None}


_FRONTEND_COUNTS = (
    "event_count", "corner_count", "density_kept_corner_count", "hdbscan_noise_count",
    "cluster_count", "track_count", "observation_count", "merged_track_count",
    "temporally_overlapping_cluster_pair_count", "temporally_overlapping_track_count",
    "logical_window_count",
)
_COLMAP_DIRECTORY = "work/03_colmap_execute"
_PAIR_HEADER = re.compile(rb"window_([0-9]{6,10})\.png window_([0-9]{6,10})\.png\n")
_MATCH_LINE = re.compile(rb"(0|[1-9][0-9]{0,9}) (0|[1-9][0-9]{0,9})\n")
_FEATURE_ROW = struct.Struct("<II")  # COLMAP x86-64 uint32 feature-index rows.


def _frontend_counts(worker: Path, frontend: dict[str, Any] | None) -> dict[str, Any]:
    if frontend is None:
        return _unavailable("no_verified_completed_frontend")
    path, identity = _verified_stage_output(worker, "work/02_frontend/frontend.json", frontend, "frontend")
    data = _read_object(path)
    if canonical_hash(data) != canonical_hash(frontend["diagnostics"]):
        raise ValueError("frontend diagnostic differs from completed checkpoint")
    counts = {name: data[name] for name in _FRONTEND_COUNTS}
    if (any(type(value) is not int or value < 0 for value in counts.values())
            or counts["logical_window_count"] == 0
            or not counts["hdbscan_noise_count"] <= counts["density_kept_corner_count"]
            <= counts["corner_count"] <= counts["event_count"]
            or not counts["merged_track_count"] <= counts["track_count"] <= counts["cluster_count"]
            or counts["cluster_count"] > counts["density_kept_corner_count"] - counts["hdbscan_noise_count"]
            or counts["temporally_overlapping_track_count"] > counts["track_count"]
            or counts["temporally_overlapping_track_count"] > counts["temporally_overlapping_cluster_pair_count"]):
        raise ValueError("invalid completed frontend diagnostic counts")
    return {"status": "available", "scope": "checkpoint_verified_frontend", "value": counts,
            "artifact": identity}


def _keypoint_counts(connection: sqlite3.Connection, windows: int, observations: int) -> dict[int, int]:
    # Require unique, indexed image or pair IDs; an arbitrary view or partial
    # SQL schema is not evidence for the frozen COLMAP database format.
    tables = {name: kind for name, kind in connection.execute("SELECT name,type FROM sqlite_master")}
    for table, key in (("images", "image_id"), ("keypoints", "image_id"), ("matches", "pair_id"),
                       ("two_view_geometries", "pair_id")):
        if tables.get(table) != "table" or [row[1] for row in connection.execute(
            f"PRAGMA table_info({table})",
        ) if row[5]] != [key]:
            raise ValueError("invalid COLMAP diagnostic table structure")
    expected_id = 1
    counts = {}
    for image, name, count, cols, size, data_type in connection.execute(
        "SELECT i.image_id, i.name, k.rows, k.cols, length(k.data), typeof(k.data) "
        "FROM images i LEFT JOIN keypoints k USING(image_id) ORDER BY i.image_id",
    ):
        if (type(image) is not int or image != expected_id or name != f"window_{expected_id:06d}.png"
                or type(count) is not int or not 0 <= count <= observations or type(cols) is not int or cols != 2
                or size != count * 8 or data_type != "blob"):
            raise ValueError("invalid COLMAP diagnostic image or keypoint row")
        counts[image] = count
        expected_id += 1
    if len(counts) != windows or sum(counts.values()) != observations or connection.execute(
        "SELECT COUNT(*) FROM keypoints",
    ).fetchone()[0] != windows:
        raise ValueError("saved COLMAP keypoint counts differ from frontend")
    return counts


def _raw_pairs(path: Path, keypoint_counts: dict[int, int]):
    """Stream ordered generated nonempty pairs, never materialize a scene graph."""
    with path.open("rb") as stream:
        previous = 0
        while (line := stream.readline(64)):
            header = _PAIR_HEADER.fullmatch(line)
            if header is None:
                raise ValueError("invalid raw correspondence pair header")
            left, right = (int(number) for number in header.groups())
            if (not 0 < left < right < MAX_IMAGE_ID or right not in keypoint_counts
                    or line != f"window_{left:06d}.png window_{right:06d}.png\n".encode()):
                raise ValueError("raw correspondence references an invalid window")
            pair_id = image_ids_to_pair_id(left, right)
            if pair_id <= previous:
                raise ValueError("raw correspondence pair order is invalid")
            previous = pair_id
            data = bytearray()
            used_left, used_right = set(), set()
            while (line := stream.readline(64)) != b"\n":
                match = _MATCH_LINE.fullmatch(line)
                if match is None:
                    raise ValueError("invalid raw correspondence feature row")
                a, b = (int(number) for number in match.groups())
                if (a >= min(keypoint_counts[left], 2 ** 32) or b >= min(keypoint_counts[right], 2 ** 32)
                        or a in used_left or b in used_right):
                    raise ValueError("raw correspondence has invalid or repeated indices")
                used_left.add(a)
                used_right.add(b)
                data.extend(_FEATURE_ROW.pack(a, b))
            if not data:
                raise ValueError("raw correspondence pair has no rows")
            yield pair_id, data


def _count_saved_colmap(raw: Path, database: Path, frontend: dict[str, int]) -> dict[str, Any]:
    # Do not interpret a journal-dependent database through immutable=1. No
    # writer may be active when this terminal-only audit is called.
    for suffix in ("-wal", "-shm", "-journal"):
        journal = database.with_name(database.name + suffix)
        if journal.exists() or journal.is_symlink():
            raise ValueError("saved COLMAP database has a journal sidecar")
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro&immutable=1", uri=True)) as connection:
        connection.execute("PRAGMA query_only=ON")
        connection.execute("PRAGMA trusted_schema=OFF")
        counts = _keypoint_counts(connection, frontend["logical_window_count"], frontend["observation_count"])
        records = iter(connection.execute(
            "SELECT m.pair_id, m.rows, m.cols, m.data, g.rows, g.cols, g.data, g.config "
            "FROM matches m LEFT JOIN two_view_geometries g USING(pair_id) ORDER BY m.pair_id",
        ))
        pairs = rows = maximum = verified = 0
        configs = Counter()
        for pair_id, raw_bytes in _raw_pairs(raw, counts):
            record = next(records, None)
            count = len(raw_bytes) // _FEATURE_ROW.size
            if (record is None or any(type(x) is not int for x in record[:3])
                    or not isinstance(record[3], bytes) or record[:4] != (pair_id, count, 2, raw_bytes)):
                raise ValueError("SQLite raw correspondences differ from saved importer input")
            inlier_count, cols, inlier_bytes, config = record[4:]
            if (type(inlier_count) is not int or not 0 <= inlier_count <= count
                    or type(cols) is not int or cols != 2 or type(config) is not int):
                raise ValueError("missing or malformed two-view geometry row")
            if inlier_count == 0:
                if config != _DEGENERATE_TWO_VIEW_CONFIG or inlier_bytes not in (None, b""):
                    raise ValueError("invalid zero-inlier geometry row")
            else:
                if (config not in _POSITIVE_TWO_VIEW_CONFIGS or inlier_count < _TWO_VIEW_MIN_NUM_INLIERS
                        or not isinstance(inlier_bytes, bytes)
                        or len(inlier_bytes) != inlier_count * _FEATURE_ROW.size):
                    raise ValueError("invalid positive-inlier geometry row")
                inliers = set(_FEATURE_ROW.iter_unpack(inlier_bytes))
                if len(inliers) != inlier_count or not inliers.issubset(_FEATURE_ROW.iter_unpack(raw_bytes)):
                    raise ValueError("geometry inliers are not unique raw correspondences")
            pairs += 1
            rows += count
            maximum = max(maximum, count)
            verified += inlier_count
            configs[int(config)] += 1
        if next(records, None) is not None or connection.execute(
            "SELECT COUNT(*) FROM two_view_geometries",
        ).fetchone()[0] != pairs:
            raise ValueError("SQLite contains image pairs absent from saved importer input")
    return {"raw_pair_count": pairs, "raw_correspondence_row_count": rows, "max_raw_rows_per_pair": maximum,
            "verified_inlier_row_count": verified, "two_view_configuration_pair_counts": dict(sorted(configs.items()))}


def _saved_colmap_diagnostics(
    worker: Path, frontend: dict[str, Any], colmap_execute: dict[str, Any] | None, *, cleanup_confirmed: bool,
) -> dict[str, Any]:
    if not cleanup_confirmed:
        return _unavailable("container_cleanup_not_confirmed")
    if frontend["status"] != "available":
        return _unavailable("no_verified_completed_frontend")
    relative_paths = {"matches": f"{_COLMAP_DIRECTORY}/all_pairs.txt", "database": f"{_COLMAP_DIRECTORY}/database.db"}
    if colmap_execute is not None:
        assets = {key: _verified_stage_output(worker, path, colmap_execute, key)
                  for key, path in relative_paths.items()}
        scope = "checkpoint_linked_saved_artifacts"
    else:
        scope = "forensic_uncheckpointed_saved_artifacts"
        try:
            paths = {key: _regular(worker / relative) for key, relative in relative_paths.items()}
            if not all(path.is_file() for path in paths.values()):
                return _unavailable("saved_colmap_artifact_missing")
            assets = {key: (path, _without_paths(file_identity(path))) for key, path in paths.items()}
        except (OSError, ValueError):
            return _unavailable("saved_colmap_artifact_not_readable")
    try:
        value = _count_saved_colmap(assets["matches"][0], assets["database"][0], frontend["value"])
    except (OSError, sqlite3.Error, ValueError):
        return _unavailable("saved_colmap_artifact_invalid_or_incomplete")
    try:
        for path, identity in assets.values():
            _verified(path, identity)
    except (OSError, ValueError):
        if colmap_execute is None:
            return _unavailable("saved_colmap_artifact_changed")
        raise
    return {"status": "available", "scope": scope, "value": value,
            "artifacts": {key: identity for key, (_, identity) in assets.items()},
            "interpretation": "saved importer and geometry tables only; not stage success or a reconstruction metric"}


def _track_ages(worker: Path, frontend: dict[str, Any] | None) -> dict[str, Any]:
    if frontend is None:
        return _unavailable("no_verified_completed_frontend")
    path, identity = _verified_stage_output(worker, "work/02_frontend/track_ages.npz", frontend, "track_ages")
    diagnostics = frontend["diagnostics"]
    with np.load(path, allow_pickle=False) as arrays:
        ids, duration = arrays["track_ids"], arrays["duration_ms"]
    if (ids.dtype != np.int64 or ids.ndim != 1 or np.any(ids < 0) or np.any(np.diff(ids) <= 0)
            or duration.dtype != np.float64 or duration.shape != ids.shape
            or not np.all(np.isfinite(duration)) or np.any(duration < 0)
            or len(ids) != diagnostics["track_count"]
            or diagnostics["track_age_definition"] != "last_minus_first_associated_corner_event_ms"):
        raise ValueError("invalid archived track ages")
    values = duration / 1000.0
    percentiles = (0, 25, 50, 75, 90, 95, 100)
    return {
        "status": "available", "track_count": int(values.size), "unit": "seconds",
        "mean_s": float(np.mean(values)) if values.size else None,
        "quantiles_s": {f"p{p}": float(v) for p, v in zip(percentiles, np.percentile(values, percentiles))}
        if values.size else None,
        "artifact": identity,
    }


def _opencv_archive_runtime(field: np.ndarray) -> dict[str, str]:
    def unique_object(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate OpenCV runtime metadata key")
        return result

    if field.shape != () or field.dtype.kind != "U" or field.dtype.itemsize > 4096:
        raise ValueError("invalid archived OpenCV runtime field")
    runtime = json.loads(field.item(), object_pairs_hook=unique_object)
    expected = {"schema", "opencv_version", "native_sha256", "system", "machine"}
    if (not isinstance(runtime, dict) or set(runtime) != expected
            or any(not isinstance(value, str) for value in runtime.values())
            or runtime["schema"] != "esfo-opencv-coordinate-runtime-v1"
            or runtime["opencv_version"] != OPENCV_VERSION
            or not re.fullmatch(r"[0-9a-f]{64}", runtime["native_sha256"])
            or any(not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", runtime[key]) for key in ("system", "machine"))):
        raise ValueError("invalid archived OpenCV runtime metadata")
    return runtime


def _local_opencv_runtime_identity() -> dict[str, str]:
    # Reading a legacy run without raw archives requires no newer worker
    # module or OpenCV extension in its analysis environment.
    from esfo.topspin_coordinate_audit import opencv_coordinate_runtime_identity

    return opencv_coordinate_runtime_identity()


def _raw_eq4_audit(
    worker: Path, frontend: dict[str, Any] | None, input_record: dict[str, Any] | None,
) -> dict[str, Any]:
    if frontend is None:
        return _unavailable("no_verified_completed_frontend")
    key = "raw_eq4_observations"
    if key not in frontend["output_files"]:
        return _unavailable("not_archived_by_worker")
    if input_record is None:
        raise ValueError("raw Eq. (4) audit requires the completed input checkpoint")
    calibration = Calibration(**input_record["input_identity"]["calibration"])
    inputs = input_record["input_identity"]
    width, height, input_events = (inputs[name] for name in ("width", "height", "event_count"))
    if any(type(value) is not int or value <= 0 for value in (width, height, input_events)):
        raise ValueError("invalid input identity for raw Eq. (4) audit")
    raw_path, raw_id = _verified_stage_output(worker, f"work/02_frontend/{key}.npz", frontend, key)
    corrected_path, corrected_id = _verified_stage_output(worker, "work/02_frontend/views.npz", frontend, "views")
    fields = ("track_ids", "window_indices", "event_counts", "time_ms", "xy")
    runtime_key = "opencv_runtime_json"
    with np.load(raw_path, allow_pickle=False) as raw:
        expected = (*fields, runtime_key) if runtime_key in raw.files else fields
        if sorted(raw.files) != sorted(expected):
            raise ValueError("invalid raw Eq. (4) archive fields")
        ids, windows, event_counts, times, xy = (raw[name] for name in fields)
        archived_runtime = _opencv_archive_runtime(raw[runtime_key]) if runtime_key in raw.files else None
    with np.load(corrected_path, allow_pickle=False) as corrected:
        if sorted(corrected.files) != ["offsets", "track_ids", "xy"]:
            raise ValueError("invalid corrected Eq. (4) archive fields")
        offsets, corrected_ids, corrected_xy = (corrected[name] for name in ("offsets", "track_ids", "xy"))
    count = frontend["diagnostics"]["observation_count"]
    logical_windows = frontend["diagnostics"]["logical_window_count"]
    if type(count) is not int or count < 0 or type(logical_windows) is not int or logical_windows <= 0:
        raise ValueError("invalid checkpoint counts for raw Eq. (4) audit")
    if (any(a.dtype != np.int64 or a.shape != (count,) for a in (ids, windows, event_counts, corrected_ids))
            or np.any(ids < 0) or np.any(event_counts <= 0) or sum(map(int, event_counts)) > input_events
            or times.dtype != np.float64 or times.shape != (count,)
            or any(a.dtype != np.float64 or a.shape != (count, 2) or not np.all(np.isfinite(a))
                   for a in (xy, corrected_xy))
            or np.any(xy < 0) or np.any(xy > (width - 1, height - 1))
            or offsets.dtype != np.int64 or offsets.shape != (logical_windows + 1,)
            or offsets[0] != 0 or offsets[-1] != count or np.any(offsets < 0) or np.any(offsets > count)
            or np.any(np.diff(offsets) < 0)):
        raise ValueError("invalid raw or corrected Eq. (4) archive rows")
    expected_windows = np.repeat(np.arange(1, logical_windows + 1, dtype=np.int64), np.diff(offsets))
    if (not np.array_equal(ids, corrected_ids) or not np.array_equal(windows, expected_windows)
            or not np.array_equal(times, windows * REFERENCE_FRONTEND.track_window_ms)):
        raise ValueError("raw and corrected Eq. (4) archive keys or times differ")
    if np.any((windows[:-1] == windows[1:]) & (ids[:-1] >= ids[1:])):
        raise ValueError("raw Eq. (4) track IDs are not strictly ordered within a window")

    def verify_archives() -> None:
        _verified(raw_path, raw_id)
        _verified(corrected_path, corrected_id)

    if archived_runtime is None:
        verify_archives()
        return _unavailable("opencv_runtime_not_archived_by_worker")
    try:
        local_runtime = _local_opencv_runtime_identity()
    except (ImportError, OSError, ValueError):
        verify_archives()
        return _unavailable("opencv_runtime_unavailable_locally")
    if archived_runtime != local_runtime:
        verify_archives()
        return _unavailable("opencv_build_differs_from_worker")

    differing_observations = 0
    max_correction_residual = 0.0
    for start, end in zip(offsets[:-1], offsets[1:]):
        if start == end:
            continue
        # Repeat exactly the worker's per-window call, never use the stored
        # comparison to alter either data stream or rerun the event frontend.
        recomputed = undistort_points(xy[start:end], calibration)
        saved = corrected_xy[start:end]
        different = np.any(recomputed.view(np.uint64) != saved.view(np.uint64), axis=1)
        if np.any(different):
            differing_observations += int(np.count_nonzero(different))
            errors = np.hypot(*(recomputed[different] - saved[different]).T)
            if not np.all(np.isfinite(errors)):
                raise ValueError("non-finite correction residual in raw Eq. (4) audit")
            max_correction_residual = max(max_correction_residual, float(np.max(errors)))
    verify_archives()
    provenance = {
        "artifacts": {"raw_eq4_observations": raw_id, "views": corrected_id},
        "calibration_sha256": canonical_hash(inputs["calibration"]),
        "opencv_runtime": archived_runtime,
        "interpretation": "paired pixel-coordinate audit only; not tracking or reconstruction accuracy",
    }
    if differing_observations:
        return {
            "status": "mismatch", "scope": "checkpoint_verified_raw_to_fixed_undistorted_eq4",
            "value": {
                "observation_count": count,
                "bitwise_differing_observation_count": differing_observations,
                "max_correction_residual_px": max_correction_residual,
            },
            **provenance,
        }
    shifts = np.hypot(*(corrected_xy - xy).T)
    if not np.all(np.isfinite(shifts)):
        raise ValueError("non-finite shift in raw Eq. (4) audit")
    nonempty_windows = int(np.count_nonzero(np.diff(offsets)))
    return {
        "status": "available", "scope": "checkpoint_verified_raw_to_fixed_undistorted_eq4",
        "value": {
            "observation_count": count, "nonempty_window_count": nonempty_windows,
            "empty_window_count": logical_windows - nonempty_windows,
            "mean_undistortion_shift_px": float(np.mean(shifts)) if count else None,
            "max_undistortion_shift_px": float(np.max(shifts)) if count else None,
        },
        **provenance,
    }


def _matched(worker: Path, optimization: dict[str, Any], *, include_denominators: bool = False) -> dict[str, Any]:
    report, _ = _verified_stage_output(worker, "work/07_optimization/optimization.json", optimization, "optimization")
    metadata = _read_object(report)["matched_colmap_comparison"]
    if metadata["status"] == "unavailable":
        return _unavailable(_token(metadata["reason"]))
    if (metadata["schema"] != "esfo-topspin-paired-reprojection-v1"
            or metadata["scope"] != SCOPE or metadata["status"] != "available"
            or metadata["key_columns"] != list(KEY_COLUMNS)
            or metadata["final_nonpositive_depth_count"] != 0
            or metadata["invalid_colmap_projection_count"] != 0):
        raise ValueError("matched reprojection diagnostic is not valid")
    path, identity = _verified_stage_output(worker, "work/07_optimization/matched_reprojection.npz", optimization,
                                           "matched_reprojection")
    with np.load(path, allow_pickle=False) as arrays:
        keys = arrays["keys"]
        observed, colmap, orbit = (arrays[name] for name in (
            "observed_xy", "colmap_residual_xy", "orbit_residual_xy",
        ))
    count = metadata["matched_observation_count"]
    residual_count = metadata["residual_count_per_method"]
    selected_count = metadata["selected_colmap_observation_count"]
    factor_count = metadata["d009_factor_count"]
    if ((include_denominators and any(type(n) is not int for n in (residual_count, selected_count, factor_count)))
            or type(count) is not int or count <= 0 or count != residual_count
            or count > min(selected_count, factor_count)
            or keys.dtype != np.int64 or keys.shape != (count, len(KEY_COLUMNS))
            or np.any(keys < 0) or np.unique(keys, axis=0).shape[0] != count
            or any(a.dtype != np.float64 or a.shape != (count, 2) or not np.all(np.isfinite(a))
                   for a in (observed, colmap, orbit))):
        raise ValueError("archived residuals violate the common observation denominator")
    result = {
        "status": "available", "scope": SCOPE, "matched_observation_count": count,
        "colmap": vars(summarize_residuals(colmap)), "orbit_after": vars(summarize_residuals(orbit)),
        "artifact": identity,
    }
    if include_denominators:
        result.update({
            "selected_colmap_observation_count": selected_count, "d009_factor_count": factor_count,
            "matched_fraction_of_selected_colmap_observations": count / selected_count,
            "matched_fraction_of_d009_factors": count / factor_count,
        })
    return result


def report(
    run_root: Path, *, allow_partial: bool = False, scope: str = "review", schema_version: int = 1,
) -> dict[str, Any]:
    if scope not in _REPORT_SCHEMA_BASES:
        raise ValueError("report scope must be review or figure7")
    if type(schema_version) is not int or schema_version not in _REPORT_SCHEMA_VERSIONS:
        raise ValueError("report schema version must be 1 or 2")
    root = run_root.resolve(strict=True)
    ledger_path, summary_path = (_regular(root / name) for name in ("ledger.json", "summary.json"))
    ledger_id, summary_id = (file_identity(path) for path in (ledger_path, summary_path))
    ledger, summary = _read_object(ledger_path), _read_object(summary_path)
    if (ledger.get("scope") != scope or summary.get("scope") != scope
            or canonical_hash(summary) != canonical_hash(summarize_ledger(ledger))):
        raise ValueError(f"ledger and persisted summary must match the fixed {scope} scope")
    if not summary["terminal"] and not allow_partial:
        raise ValueError(f"{scope} is not terminal; use --allow-partial for a snapshot")
    code = summary["code_identity"]
    if (code.get("git_dirty") is not False or not re.fullmatch(r"[0-9a-f]{40}", code["git_revision"])
            or not re.fullmatch(r"[0-9a-f]{64}", code["source_tree_sha256"])
            or not re.fullmatch(r"sha256:[0-9a-f]{64}", summary["image_id"])):
        raise ValueError("review does not bind a clean revision and an immutable image")
    scenes = {}
    for scene in summary["scene_order"]:
        row = summary["scenes"][scene]
        status, failure = row["status"], row.get("first_failure")
        item = {"status": status, "elapsed_s": row.get("elapsed_s"),
                "cgroup_memory_peak_bytes": row.get("cgroup_memory_peak_bytes"),
                "first_failure": {key: _token(failure[key]) for key in ("stage", "code", "detail_code")
                                  if key in failure} if failure is not None else None,
                "container_cleanup_confirmed": None,
                "signed_frequency_hz": None,
                "frontend_diagnostics": _unavailable("scene_not_terminal"),
                "colmap_saved_diagnostics": _unavailable("scene_not_terminal"),
                "raw_eq4_coordinate_audit": _unavailable("scene_not_terminal"),
                "track_age": _unavailable("scene_not_terminal"),
                "fig10_style_matched_reprojection": _unavailable("scene_not_terminal")}
        if status in {"completed", "failed"}:
            directory = _regular(root / "scenes" / scene)
            worker = _regular(directory / "worker")
            for name in ("container_result.json", "worker/scene_result.json", "worker/active_stage.json", "worker/stages"):
                _regular(directory / name)
            checkpoints = _checkpoints(worker, row, summary)
            if _without_paths(_finalize_scene(scene, directory, summary)) != _without_paths(row):
                raise ValueError(f"scene verification disagrees with recorded outcome for {scene}")
            item["container_cleanup_confirmed"] = row["blocks_next_scene"] is False
            if status == "completed" and item["container_cleanup_confirmed"]:
                item["signed_frequency_hz"] = row["signed_frequency_hz"]
            item["frontend_diagnostics"] = _frontend_counts(worker, checkpoints.get("frontend"))
            item["raw_eq4_coordinate_audit"] = (
                _raw_eq4_audit(worker, checkpoints.get("frontend"), checkpoints.get("input"))
                if item["container_cleanup_confirmed"] else _unavailable("container_cleanup_not_confirmed")
            )
            item["colmap_saved_diagnostics"] = _saved_colmap_diagnostics(
                worker, item["frontend_diagnostics"], checkpoints.get("colmap_execute"),
                cleanup_confirmed=item["container_cleanup_confirmed"],
            )
            item["track_age"] = _track_ages(worker, checkpoints.get("frontend"))
            item["fig10_style_matched_reprojection"] = (
                _matched(worker, checkpoints["optimization"], include_denominators=schema_version == 2)
                if status == "completed" and item["container_cleanup_confirmed"]
                else _unavailable("no_verified_successful_reconstruction")
            )
        scenes[scene] = item
    _verified(ledger_path, ledger_id)
    _verified(summary_path, summary_id)
    figure_scope = {"track_age": "exploratory last minus first associated corner; not continuous visibility",
                    "fig10": "exploratory matched residuals on the same pixels; not external accuracy"}
    if scope == "figure7":
        figure_scope["fig7"] = (
            "single paper-named scene; complete-archive tracking and reconstruction diagnostic, "
            "not the paper's plotted revolution or a quantitative reproduction"
        )
    return {
        "schema": f"{_REPORT_SCHEMA_BASES[scope]}-v{schema_version}", "scope": scope, "terminal": summary["terminal"],
        "partial": not summary["terminal"], "scene_denominator": summary["scene_denominator"],
        "scene_order": summary["scene_order"], "status_counts": summary["status_counts"],
        "failure_counts": summary["failure_counts"], "scenes": scenes,
        "code_identity": {k: code[k] for k in ("git_dirty", "git_revision", "source_tree_sha256")},
        "image_id": summary["image_id"],
        "ledger": _without_paths(ledger_id), "summary": _without_paths(summary_id),
        "dataset_attribution": summary["dataset_attribution"],
        "figure_scope": figure_scope,
        "metric_scene_counts": {
            metric: sum(row[metric]["status"] == "available" for row in scenes.values())
            for metric in ("track_age", "fig10_style_matched_reprojection")
        },
        "unavailable_metrics": summary["unavailable_metrics"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--allow-partial", action="store_true", help="accept a non-terminal ledger snapshot")
    parser.add_argument("--scope", choices=tuple(_REPORT_SCHEMA_BASES), default="review")
    parser.add_argument("--schema-version", type=int, choices=_REPORT_SCHEMA_VERSIONS, default=1,
                        help="use version 2 to include matched-residual population counts (default: 1)")
    args = parser.parse_args()
    try:
        result = report(args.run_root, allow_partial=args.allow_partial, scope=args.scope,
                        schema_version=args.schema_version)
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(2, f"eSfO TOPSPIN {args.scope} report: {error}\n")


if __name__ == "__main__":
    main()
