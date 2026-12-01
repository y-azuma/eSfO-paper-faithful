#!/usr/bin/env python3
"""Compare two verified terminal TOPSPIN diagnostics, without modifying either run.

Supply reports from scripts.report_topspin_review (without --allow-partial).
Exit 0 means compared evidence matched, 1 an observed difference, 2 invalid
or stale evidence, and 3 incomplete comparison. NPZ comparisons use exact
array bits, SQLite comparisons use logical row contents, and raw pairs use
exact file bytes; physical NPZ/SQLite hashes are retained as provenance.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
import struct
from typing import Any
import zipfile


SCENES = ("camera-diagonal-slow", "hubble-perpendicular-med", "tdrs-sideon-fast")
STAGES = ("input", "frontend", "colmap_execute", "colmap_validate", "frequency",
          "geometry", "optimization", "scene_report")
FRONT_COUNTS = (
    "event_count", "corner_count", "density_kept_corner_count", "hdbscan_noise_count", "cluster_count",
    "track_count", "observation_count", "merged_track_count", "temporally_overlapping_cluster_pair_count",
    "temporally_overlapping_track_count", "logical_window_count",
)
GEOMETRY_COUNTS = ("raw_pair_count", "raw_correspondence_row_count", "max_raw_rows_per_pair",
                   "verified_inlier_row_count", "two_view_configuration_pair_counts")
SHA256 = re.compile(r"[0-9a-f]{64}\Z")
TOKEN = re.compile(r"[A-Za-z0-9_.-]+\Z")
DB_TABLES = {"cameras": "camera_id", "images": "image_id", "keypoints": "image_id", "matches": "pair_id"}
NPZ_ARRAYS = {
    "corrected_views_npz": {"offsets", "track_ids", "xy"},
    "track_ages_npz": {"track_ids", "duration_ms"},
    "matched_reprojection_npz": {"keys", "observed_xy", "colmap_residual_xy", "orbit_residual_xy"},
}
MAP_PATH = "work/03_colmap_execute"
EXPECTED_OLD_FAILURE = {"stage": "colmap", "code": "colmap_execution_failure", "detail_code": "RuntimeError"}
EXPECTED_NEW_FAILURE = {
    **{scene: {"stage": "colmap", "code": "colmap_method_failure", "detail_code": "no_verified_pairs"}
       for scene in SCENES[:2]},
    SCENES[2]: {"stage": "colmap", "code": "colmap_execution_failure", "detail_code": "ColmapCommandExit"},
}
MAPPER_EXIT = re.compile(r"^COLMAP mapper exited with (-?[0-9]{1,4}); see 03_mapper\.stderr\.txt(?:;|$)")
MAPPER_REASON_LINES = {
    "no_images_with_verified_matches": re.compile(
        rb"^W[0-9]{4} .* incremental_mapper\.cc:349\] No images with matches found in the database\s*$",
    ),
    "no_good_initial_image_pair": re.compile(
        rb"^I[0-9]{4} .* incremental_mapper\.cc:[0-9]+\] => No good initial image pair found\.\s*$",
    ),
    "failed_to_create_sparse_model": re.compile(
        rb"^E[0-9]{4} .* sfm\.cc:266\] failed to create sparse model\s*$",
    ),
}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical(value: Any) -> str:
    return digest(json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"),
                             sort_keys=True).encode("utf-8"))


def regular(path: Path) -> Path:
    if path != path.resolve() or not path.is_file():
        raise ValueError(f"missing or linked evidence file: {path.name}")
    return path


def disk_identity(path: Path) -> dict[str, Any]:
    h = hashlib.sha256()
    size = 0
    with regular(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
            size += len(block)
    return {"sha256": h.hexdigest(), "size_bytes": size}


def require_identity(identity: dict[str, Any]) -> dict[str, Any]:
    checksum, size = identity["sha256"], identity["size_bytes"]
    if not isinstance(checksum, str) or not SHA256.fullmatch(checksum) or type(size) is not int or size < 0:
        raise ValueError("invalid evidence identity")
    return {"sha256": checksum, "size_bytes": size}


def bound(path: Path, expected: dict[str, Any]) -> dict[str, Any]:
    identity = disk_identity(path)
    if identity != require_identity(expected):
        raise ValueError(f"stale or modified evidence: {path.name}")
    return identity


def read_json(path: Path, expected: dict[str, Any] | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    data = regular(path).read_bytes()
    identity = {"sha256": digest(data), "size_bytes": len(data)}
    if expected is not None and identity != require_identity(expected):
        raise ValueError(f"stale or modified evidence: {path.name}")
    obj = json.loads(data)
    if not isinstance(obj, dict):
        raise ValueError(f"expected JSON object: {path.name}")
    return obj, identity


def npz_identity(path: Path, expected_keys: set[str], physical: dict) -> dict:
    import numpy as np

    arrays = {}
    with np.load(regular(path), allow_pickle=False) as archive:
        if len(archive.files) != len(expected_keys) or set(archive.files) != expected_keys:
            raise ValueError(f"unexpected NPZ fields: {path.name}")
        for key in sorted(expected_keys):
            array = archive[key]
            if array.dtype.kind not in ("i", "f") or array.dtype.itemsize != 8:
                raise ValueError(f"unexpected NPZ dtype: {path.name}")
            arr = np.ascontiguousarray(array)
            arrays[key] = {"dtype": array.dtype.str, "shape": list(array.shape),
                           "array_bits_sha256": digest(arr.reshape(-1).view(np.uint8))}
    bound(path, physical)
    return {"file": physical, "arrays": arrays}


def database_diagnostics(path: Path, physical: dict) -> tuple[dict, dict]:
    for suffix in ("-wal", "-shm", "-journal"):
        sidecar = path.with_name(path.name + suffix)
        if sidecar.exists() or sidecar.is_symlink():
            raise ValueError("COLMAP database is not a standalone closed snapshot")
    tables, config_hist, inlier_hist = {}, Counter(), Counter()
    with closing(sqlite3.connect(regular(path).as_uri() + "?mode=ro&immutable=1", uri=True)) as conn:
        conn.execute("PRAGMA query_only=ON")
        conn.execute("PRAGMA trusted_schema=OFF")
        for table, pk in (*DB_TABLES.items(), ("two_view_geometries", "pair_id")):
            if conn.execute("SELECT type FROM sqlite_master WHERE name = ?", (table,)).fetchone() != ("table",):
                raise ValueError(f"not a real COLMAP table: {table}")
            if [row[1] for row in conn.execute(f"PRAGMA table_info({table})") if row[5]] != [pk]:
                raise ValueError(f"missing COLMAP primary key: {table}")
        for table, pk in DB_TABLES.items():
            h = hashlib.sha256()
            cursor = conn.execute(f"SELECT * FROM {table} ORDER BY {pk}")
            fields = tuple(col[0] for col in cursor.description)
            size = 0
            for row in cursor:
                values = [{"blob_sha256": digest(v), "blob_size_bytes": len(v)}
                          if isinstance(v, bytes) else v for v in row]
                h.update(bytes.fromhex(canonical(values)))
                size += 1
            tables[table] = {"columns": fields, "rows": size, "logical_rows_sha256": h.hexdigest()}
        h = hashlib.sha256()
        total = 0
        for pair, config, count in conn.execute("SELECT pair_id, config, rows FROM two_view_geometries ORDER BY pair_id"):
            if any(type(v) is not int or v < 0 for v in (pair, config, count)) or pair <= 0:
                raise ValueError("invalid saved geometry row")
            h.update(struct.pack(">qqq", pair, config, count))
            config_hist[config] += 1
            inlier_hist[count] += 1
            total += count
    bound(path, physical)
    return ({"file": physical, "tables": tables},
            {"file": physical, "pair_config_rows_sha256": h.hexdigest(),
             "pairs": sum(inlier_hist.values()), "inlier_rows": total,
             "pairs_by_geometry_config": {str(k): v for k, v in sorted(config_hist.items())},
             "pairs_by_inlier_count": {str(k): v for k, v in sorted(inlier_hist.items())}})


def mapper_observation(worker: Path, row: dict, execute: dict) -> tuple[dict, str | None]:
    root = worker / MAP_PATH
    failure = row.get("first_failure") or {}
    failure_message = failure.get("message") or ""
    # This exact reviewed relabel retains the original command failure after
    # a typed prefix. Do not normalize other messages or failure labels.
    if (failure.get("code"), failure.get("detail_code")) == ("colmap_method_failure", "no_verified_pairs"):
        failure_message = failure_message.removeprefix("no_verified_pairs: ")
    exit_match = MAPPER_EXIT.match(failure_message)
    exit_code = int(exit_match[1]) if exit_match else None
    if execute:
        record, _ = read_json(root / "execution.json", execute["execution"])
        commands = record["commands"]
        if (len(commands) != 4 or "mapper" not in commands[2]["argv"] or
                type(commands[2]["returncode"]) is not int or commands[2]["returncode"] != 0):
            raise ValueError("successful COLMAP checkpoint lacks successful mapper record")
        exit_code = 0

    logs, observed = {}, set()
    for stream in ("stdout", "stderr"):
        path = root / "logs" / f"03_mapper.{stream}.txt"
        expected = execute.get(f"log_03_mapper_{stream}")
        if not path.is_file() and expected is None:
            continue
        logs[stream] = disk_identity(path) if expected is None else bound(path, expected)
        with regular(path).open("rb") as handle:
            for line in handle:
                observed.update(label for label, regex in MAPPER_REASON_LINES.items() if regex.fullmatch(line))
        bound(path, logs[stream])

    models = root / "models"
    registered_output_directories = None
    other_model_entries = None
    if models.is_dir():
        if models != models.resolve():
            raise ValueError("linked model output directory")
        entries = list(models.iterdir())
        if any(item.is_symlink() for item in entries):
            raise ValueError("linked evidence in mapper output directory")
        nonempty = [item for item in entries if item.is_dir() and item.name.isdecimal()
                    and all((item / f"{name}.bin").resolve() == item / f"{name}.bin"
                            and (item / f"{name}.bin").is_file() for name in ("cameras", "images", "points3D"))]
        registered_output_directories = len(nonempty)
        other_model_entries = len(entries) - len(nonempty)

    empty_graph = "no_images_with_verified_matches" in observed
    no_pair = "no_good_initial_image_pair" in observed
    failed_model = "failed_to_create_sparse_model" in observed
    reason = None
    if exit_code == 0:
        reason = "mapper_exited_zero"
    elif exit_code == 1 and failed_model and (empty_graph != no_pair):
        reason = "no_images_with_verified_matches" if empty_graph else "no_good_initial_image_pair"
    observation = {"exit_code": exit_code, "model_output_count": registered_output_directories,
                   "other_model_output_entries": other_model_entries, "reason": reason,
                   "recognized_log_lines": sorted(observed), "logs": logs,
                   "scope": "completed_stage_artifact" if execute else "forensic_uncheckpointed_mapper_files"}
    unavailable = None
    if not logs:
        unavailable = "mapper_log_files_unavailable"
    elif reason is None or registered_output_directories is None:
        unavailable = "mapper_exit_or_pinned_reason_or_model_directory_unavailable"
    return observation, unavailable


def checkpoints(worker: Path, row: dict, code: dict, image: str) -> dict[str, tuple[str, dict]]:
    data = {}
    prior = None
    for index, entry in enumerate(row["stage_checkpoints"], 1):
        name = entry["stage"]
        if index > len(STAGES) or STAGES[index - 1] != name:
            raise ValueError("non-prefix scene stage checkpoints")
        packet, identity = read_json(worker / "stages" / f"{index:02d}_{name}.stage.json", entry["artifact"])
        record = packet["record"]
        status = record["status"]
        if (packet["schema"] != "esfo-stage-checkpoint-v1" or record["schema"] != "esfo-stage-record-v1"
                or name != record["stage"] or status not in {"completed", "failed"}
                or (status == "failed" and index != len(row["stage_checkpoints"]))
                or (record["failure"] is None) != (status == "completed")
                or record["upstream_record_sha256"] != (None if prior is None else prior["sha256"])
                or (prior is not None and require_identity(record["input_identity"]["upstream_checkpoint"]) != prior)
                or packet["record_sha256"] != canonical(record)
                or packet["fingerprint"] != record["fingerprint"]
                or any(record["code_identity"].get(key) != code[key] for key in ("git_revision", "source_tree_sha256"))
                or record["dependencies"]["image_id"] != image):
            raise ValueError(f"invalid stage checkpoint: {name}")
        data[name] = (status, record)
        prior = identity
    if row["status"] == "completed" and (len(data) != len(STAGES) or data[STAGES[-1]][0] != "completed"):
        raise ValueError("successful scene lacks complete stages")
    return data


def reported_diagnostic(diag: dict | None, available_value: Any = None) -> tuple[Any, str | None]:
    if diag is None:
        return None, "absent_from_report"
    if diag["status"] == "available":
        return available_value, None
    reason = diag.get("reason", diag["status"])
    return None, reason if isinstance(reason, str) and TOKEN.fullmatch(reason) else "not_available"


def counts(value: dict, keys: tuple[str, ...]) -> dict:
    selected = {key: value[key] for key in keys}
    for key, count in selected.items():
        if key == "two_view_configuration_pair_counts":
            if not isinstance(count, dict) or any(not re.fullmatch(r"[0-9]+", k) for k in count):
                raise ValueError("invalid geometry configuration counts")
            vals = count.values()
        else:
            vals = (count,)
        if any(type(v) is not int or v < 0 for v in vals):
            raise ValueError(f"invalid count: {key}")
    return selected


def scene_evidence(worker: Path, row: dict, report: dict, stages: dict) -> dict:
    proofs: dict[str, tuple[Any, str | None]] = {}

    def file_evidence(name: str, rel: str, *expectations: dict | None) -> None:
        expected = [require_identity(e) for e in expectations if e is not None]
        if not expected:
            proofs[name] = (None, "not_bound_to_completed_stage_or_verified_report")
            return
        if any(item != expected[0] for item in expected):
            raise ValueError(f"checkpoint and reporter disagree: {name}")
        path = worker / rel
        identity = bound(path, expected[0])
        proofs[name] = (npz_identity(path, NPZ_ARRAYS[name], identity) if name in NPZ_ARRAYS else identity, None)

    def outputs(stage: str) -> dict:
        status, record = stages.get(stage, (None, {}))
        return record["output_files"] if status == "completed" else {}

    front = report.get("frontend_diagnostics")
    front_ok = front is not None and front["status"] == "available"
    colmap = report.get("colmap_saved_diagnostics")
    colmap_ok = colmap is not None and colmap["status"] == "available"
    colmap_artifacts = colmap["artifacts"] if colmap_ok else {}
    fig10 = report.get("fig10_style_matched_reprojection")
    fig10_ok = fig10 is not None and fig10["status"] == "available"
    track = report.get("track_age") or {}
    front_out = outputs("frontend")
    file_evidence("corrected_views_npz", "work/02_frontend/views.npz", front_out.get("views"))
    file_evidence("track_ages_npz", "work/02_frontend/track_ages.npz", front_out.get("track_ages"),
                  track.get("artifact") if track.get("status") == "available" else None)
    if front_ok:
        stage_out = front_out.get("frontend")
        if stage_out is None or require_identity(stage_out) != require_identity(front["artifact"]):
            raise ValueError("frontend counts lack matching checkpoint output")
        on_disk, _ = read_json(worker / "work/02_frontend/frontend.json", stage_out)
        fronts = counts(front["value"], FRONT_COUNTS)
        if fronts != counts(on_disk, FRONT_COUNTS) or fronts != counts(stages["frontend"][1]["diagnostics"], FRONT_COUNTS):
            raise ValueError("reported frontend counts differ from archived stage")
    else:
        fronts = None
    proofs["frontend_counts"] = reported_diagnostic(front, fronts)
    execution_outputs = outputs("colmap_execute")
    file_evidence("all_pairs_text", f"{MAP_PATH}/all_pairs.txt", execution_outputs.get("matches"),
                  colmap_artifacts.get("matches"))
    geometry_counts = None
    completed_db = execution_outputs.get("database")
    report_db = None
    if colmap_ok:
        if not {"database", "matches"}.issubset(colmap_artifacts):
            raise ValueError("COLMAP counts lack matching saved files")
        report_db = require_identity(colmap_artifacts["database"])
        geometry_counts = counts(colmap["value"], GEOMETRY_COUNTS)
        if sum(geometry_counts["two_view_configuration_pair_counts"].values()) != geometry_counts["raw_pair_count"]:
            raise ValueError("geometry configuration counts differ from pair count")
    proofs["saved_colmap_counts"] = reported_diagnostic(colmap, geometry_counts)
    expected_db = require_identity(completed_db) if completed_db is not None else report_db
    if expected_db is not None:
        if report_db is not None and expected_db != report_db:
            raise ValueError("checkpoint and report bind different saved COLMAP databases")
        db_path = worker / MAP_PATH / "database.db"
        bound(db_path, expected_db)
        tables, geometries = database_diagnostics(db_path, expected_db)
        if geometry_counts is not None and (geometries["pairs"] != geometry_counts["raw_pair_count"]
                or geometries["inlier_rows"] != geometry_counts["verified_inlier_row_count"]
                or geometries["pairs_by_geometry_config"] != geometry_counts["two_view_configuration_pair_counts"]):
            raise ValueError("reported verification counts do not match saved database")
        proofs["colmap_logical_tables"] = (tables, None)
        proofs["colmap_geometry_by_pair"] = (geometries, None)
    else:
        proofs["colmap_logical_tables"] = (None, "no_verified_saved_colmap_database")
        proofs["colmap_geometry_by_pair"] = (None, "no_verified_saved_colmap_database")
    proofs["mapper_exit_model_reason"] = mapper_observation(worker, row, execution_outputs)
    if fig10_ok:
        if row["status"] != "completed" or "matched_reprojection" not in outputs("optimization"):
            raise ValueError("reprojection evidence attached to an incomplete reconstruction")
        file_evidence("matched_reprojection_npz", "work/07_optimization/matched_reprojection.npz",
                      outputs("optimization")["matched_reprojection"], fig10["artifact"])
    else:
        proofs["matched_reprojection_npz"] = reported_diagnostic(fig10)
    # Compare the scientific input payload, not absolute paths/acquisition times.
    if "input" in stages and stages["input"][0] == "completed":
        inputs = stages["input"][1]["input_identity"]
        core = {k: inputs[k] for k in ("width", "height", "event_count", "calibration", "timestamp_unit")}
        core["converted_files"] = {k: require_identity(inputs["converted_files"][k])
                                   for k in ("calib.txt", "events.npz", "meta.json")}
        archive = require_identity(inputs["archive"])
        proofs["scene_input_identity"] = ({"converted_inputs_and_calibration_sha256": canonical(core),
                                           "source_archive": archive}, None)
    else:
        proofs["scene_input_identity"] = (None, "no_completed_input_checkpoint")
    return proofs


def load_run(root: Path, report_path: Path) -> dict:
    root = root.resolve(strict=True)
    report_path = report_path.parent.resolve(strict=True) / report_path.name
    if not root.is_dir():
        raise ValueError("run root is not a directory")
    report, report_hash = read_json(report_path)
    ledger, ledger_hash = read_json(root / "ledger.json", report["ledger"])
    summary, summary_hash = read_json(root / "summary.json", report["summary"])
    if (report["schema"] != "esfo-topspin-review-report-v1" or ledger["schema"] != "esfo-topspin-batch-v1"
            or summary["schema"] != "esfo-topspin-batch-summary-v1" or report["partial"] is not False
            or summary["terminal"] is not True or report["terminal"] is not True
            or any(record["scope"] != "review" or tuple(record["scene_order"]) != SCENES
                   or set(record["scenes"]) != set(SCENES) for record in (report, ledger, summary))
            or any(record["scene_denominator"] != len(SCENES) for record in (report, summary))
            or ledger["scenes"] != summary["scenes"]):
        raise ValueError("expected the fixed terminal three-scene review")
    full_code = summary["code_identity"]
    code = {k: full_code[k] for k in ("git_dirty", "git_revision", "source_tree_sha256")}
    image = summary["image_id"]
    if (report["image_id"] != image or ledger["image_id"] != image or code != report["code_identity"]
            or full_code != ledger["code_identity"] or code["git_dirty"] is not False
            or not re.fullmatch(r"[0-9a-f]{40}", code["git_revision"])
            or not SHA256.fullmatch(code["source_tree_sha256"]) or not re.fullmatch(r"sha256:[0-9a-f]{64}", image)):
        raise ValueError("run and report code/image identities do not match")
    actual = Counter(row["status"] for row in summary["scenes"].values())
    status_counts = {status: actual[status] for status in ("completed", "failed", "pending", "running")}
    if actual.keys() - {"completed", "failed"} or any(record["status_counts"] != status_counts for record in (report, summary)):
        raise ValueError("terminal scene outcomes do not agree with status counts")
    scenes = {}
    for scene in SCENES:
        row, item = summary["scenes"][scene], report["scenes"][scene]
        failure = row.get("first_failure")
        label = {k: failure[k] for k in ("stage", "code", "detail_code") if k in failure} if failure is not None else None
        if (any(row.get(k) != item.get(k) for k in ("status", "elapsed_s", "cgroup_memory_peak_bytes"))
                or label != item["first_failure"] or row["blocks_next_scene"] is not False
                or item["container_cleanup_confirmed"] is not True
                or (row["status"] == "failed") != (label is not None)
                or (label is not None and any(not TOKEN.fullmatch(v) for v in label.values()))):
            raise ValueError(f"unverified terminal scene outcome or cleanup: {scene}")
        elapsed = row.get("elapsed_s")
        if elapsed is not None and (type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0):
            raise ValueError(f"invalid scene runtime: {scene}")
        peak = row.get("cgroup_memory_peak_bytes")
        if peak is not None and (type(peak) is not int or peak < 0):
            raise ValueError(f"invalid cgroup memory peak: {scene}")
        scene_root = root / "scenes" / scene
        bound(scene_root / "container_result.json", row["container_report"])
        worker = scene_root / "worker"
        if row.get("worker_report") is not None:
            bound(worker / "scene_result.json", row["worker_report"])
        stages = checkpoints(worker, row, code, image)
        scenes[scene] = {"status": row["status"], "failure": label, "elapsed_s": elapsed,
                         "cgroup_memory_peak_bytes": peak,
                         "stages": {name: stages[name][0] if name in stages else "no_checkpoint" for name in STAGES},
                         "proofs": scene_evidence(worker, row, item, stages)}
    # Refuse to compare a batch that changed while its evidence was being read.
    for path, identity in ((report_path, report_hash), (root / "ledger.json", ledger_hash),
                           (root / "summary.json", summary_hash)):
        bound(path, identity)
    return {"code_identity": code, "image_id": image, "report": report_hash, "ledger": ledger_hash,
            "summary": summary_hash, "status_counts": status_counts, "scenes": scenes}


def logical_measurement(name: str, measurement: Any) -> Any:
    if measurement is None:
        return None
    if name in NPZ_ARRAYS:
        return measurement["arrays"]
    if name in ("colmap_logical_tables", "colmap_geometry_by_pair"):
        return {k: v for k, v in measurement.items() if k != "file"}
    if name == "mapper_exit_model_reason":
        return {k: measurement[k] for k in ("exit_code", "model_output_count", "other_model_output_entries", "reason")}
    return measurement


def comparison(name: str, a: tuple, b: tuple) -> dict:
    old, old_reason = a
    new, new_reason = b
    status = "unavailable" if old_reason is not None or new_reason is not None else (
        "exact_match" if logical_measurement(name, old) == logical_measurement(name, new) else "different"
    )
    return {"status": status, "old": old, "new": new, "old_reason": old_reason, "new_reason": new_reason}


def ratio(old: float | None, new: float | None) -> float | None:
    value = old / new if old is not None and new is not None and old > 0 and new > 0 else None
    return value if value is not None and math.isfinite(value) else None


def total_elapsed(run: dict) -> float | None:
    values = [run["scenes"][scene]["elapsed_s"] for scene in SCENES]
    return sum(values) if all(value is not None for value in values) else None


def compare(old: dict, new: dict) -> dict:
    decisions = []
    missing = []
    scenes = {}
    for scene in SCENES:
        a, b = old["scenes"][scene], new["scenes"][scene]
        evidence = {k: comparison(k, p, b["proofs"][k]) for k, p in a["proofs"].items()}
        status_parity = a["status"] == b["status"]
        progress_parity = a["stages"] == b["stages"]
        fail_stage_parity = (a["failure"] or {}).get("stage") == (b["failure"] or {}).get("stage")
        expected_transition = a["failure"] == EXPECTED_OLD_FAILURE and b["failure"] == EXPECTED_NEW_FAILURE[scene]
        decisions += [status_parity, progress_parity, fail_stage_parity, expected_transition]
        for name, item in evidence.items():
            if item["status"] == "different":
                decisions.append(False)
            elif item["status"] == "unavailable" and (name != "matched_reprojection_npz" or a["status"] == "completed"):
                missing.append({"scene": scene, "evidence": name})
        verification_only = (
            status_parity and progress_parity and fail_stage_parity and expected_transition
            and evidence["colmap_geometry_by_pair"]["status"] == "different"
            and all(evidence[k]["status"] == "exact_match" for k in (
                "scene_input_identity", "corrected_views_npz", "track_ages_npz", "frontend_counts", "all_pairs_text",
                "colmap_logical_tables", "mapper_exit_model_reason",
            ))
            and evidence["matched_reprojection_npz"]["status"] in {"exact_match", "unavailable"}
        )
        scenes[scene] = {"old_status": a["status"], "new_status": b["status"], "status_parity": status_parity,
                         "old_first_failure": a["failure"], "new_first_failure": b["failure"],
                         "first_failure_stage_parity": fail_stage_parity,
                         "failure_label_parity": a["failure"] == b["failure"],
                         "failure_label_transition": {"status": "expected" if expected_transition else "unexpected",
                                                      "expected_old": EXPECTED_OLD_FAILURE,
                                                      "expected_new": EXPECTED_NEW_FAILURE[scene]},
                         "stage_progress_parity": progress_parity,
                         "verification_difference_assessment": (
                             "isolated_to_saved_geometry_possible_colmap_multithreading_not_proven"
                             if verification_only else None
                         ),
                         "stages": {name: {"old": a["stages"][name], "new": b["stages"][name]}
                                    for name in STAGES},
                         "elapsed_s": {"old": a["elapsed_s"], "new": b["elapsed_s"]},
                         "cgroup_memory_peak_bytes": {key: item["cgroup_memory_peak_bytes"]
                                                      for key, item in (("old", a), ("new", b))},
                         "speed_ratio_old_over_new": ratio(a["elapsed_s"], b["elapsed_s"]),
                         "scientific_evidence": evidence}
    elapsed = {key: total_elapsed(run) for key, run in (("old", old), ("new", new))}
    return {"schema": "esfo-topspin-cross-run-diagnostic-v1", "scene_denominator": len(SCENES),
            "status": "different" if not all(decisions) else "inconclusive" if missing else "matched_compared_evidence",
            "runs": {key: {k: v for k, v in run.items() if k != "scenes"} for key, run in (("old", old), ("new", new))},
            "scenes": scenes, "missing_required_comparisons": missing,
            "elapsed_s_sum_of_scene_attempts": elapsed, "speed_ratio_old_over_new": ratio(**elapsed),
            "limitations": ["Fixed three diagnostic scenes only, not the full benchmark or ground-truth accuracy.",
                            "NPZ array bits and SQLite logical rows are compared exactly, not by physical ZIP/database layout.",
                            "Saved mapper evidence from a failed stage is forensic; no rerun or automatic classification.",
                            "An isolated verification difference may be compatible with COLMAP multithreading; this comparison cannot establish its cause.",
                            "Runtime ratios are observed attempt wall times, never a forecast or accuracy claim."]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("old_root", "new_root", "old_verified_report", "new_verified_report"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    try:
        if args.old_root.resolve() == args.new_root.resolve():
            raise ValueError("compare two distinct run roots")
        result = compare(load_run(args.old_root, args.old_verified_report), load_run(args.new_root, args.new_verified_report))
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
        return {"matched_compared_evidence": 0, "different": 1, "inconclusive": 3}[result["status"]]
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError, ImportError, sqlite3.Error,
            zipfile.BadZipFile, EOFError) as exc:
        parser.exit(2, f"Invalid comparison evidence: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
