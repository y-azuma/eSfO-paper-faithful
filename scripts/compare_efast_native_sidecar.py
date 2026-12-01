"""Compare completed, supervised D-016 runs without re-running any stage."""

from __future__ import annotations

import argparse
from contextlib import closing
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import sqlite3
from typing import Any

import numpy as np

from esfo.provenance import canonical_hash, file_identity
from esfo.stages import (
    STAGE_CHECKPOINT_SCHEMA, STAGE_RECORD_SCHEMA, make_stage_fingerprint,
)
from scripts.run_topspin_distorted_fixture import EVIDENCE_SCHEMA, PROFILE


_ARCHIVE = Path(__file__).resolve().parents[1] / "artifacts/gate_d/distorted_raw_evidence_summary.json"
_SHA256 = re.compile(r"[0-9a-f]{64}")
_REPORTS = {
    "input": "input", "frontend": "frontend", "colmap_execute": "execution",
    "colmap_validate": "colmap", "frequency": "frequency", "geometry": "geometry",
    "optimization": "optimization", "scene_report": "scene",
}
_NPZ = ("views", "track_ages", "parameters", "matched_reprojection")
_COLMAP_MODELS = tuple(
    f"{name}_{form}" for name in ("cameras", "images", "points3D") for form in ("bin", "txt")
)
_REQUIRED = {*_REPORTS.values(), *_NPZ, "database", "matches", *_COLMAP_MODELS}
_TABLES = {
    "cameras": "camera_id", "images": "image_id", "keypoints": "image_id",
    "matches": "pair_id", "two_view_geometries": "pair_id",
}


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _load(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    _require(isinstance(data, dict), "expected a JSON object")
    return data


def _identity(path: Path) -> dict[str, Any]:
    _require(path.is_file() and not path.is_symlink(), "expected a regular evidence file")
    return {k: v for k, v in file_identity(path).items() if k != "path"}


def _outputs(record: dict, root: Path, stage: str, index: int) -> dict[str, tuple[Path, dict]]:
    result = {}
    for name, expected in record["output_files"].items():
        archived = PurePosixPath(expected["path"])
        _require(archived.is_relative_to("/output") and ".." not in archived.parts,
                 f"{stage}/{name}: invalid archived output location")
        rel = archived.relative_to("/output")
        stage_dir = root / "work" / f"{index:02d}_{stage}"
        path = root / rel
        resolved = path.resolve()
        _require(resolved.is_relative_to(stage_dir) and path == resolved,
                 f"{stage}/{name}: invalid output location")
        found = _identity(path)
        _require(all(found[key] == expected[key] for key in ("sha256", "size_bytes")),
                 f"{stage}/{name}: archived output identity does not match")
        result[name] = (path, found)
    return result


def _attempt(path: Path, archive: dict, *, native: bool) -> dict:
    root = path.resolve(strict=True) / "worker"
    scene_path = root / "scene_result.json"
    evidence_path = root / "distorted_fixture_evidence.json"
    container_path = root.parent / "container_result.json"
    evidence, scene, container = map(_load, (evidence_path, scene_path, container_path))
    ids = {name: _identity(file)["sha256"] for name, file in (
        ("distorted_fixture_evidence", evidence_path), ("scene_result", scene_path),
        ("container_result", container_path),
    )}
    if not native:
        _require(ids == archive["raw_artifact_sha256"], "Python reference differs from committed archive")
    deps, code = evidence["dependencies"], evidence["code"]
    good_evidence = (
        evidence["schema"] == EVIDENCE_SCHEMA and evidence["profile"] == PROFILE
        and evidence["public_data_used"] is False and evidence["status"] == "passed"
        and evidence["first_failure"] is None and evidence["scene_result"] == _identity(scene_path)
        and evidence["fixture_semantic_sha256"] == archive["fixture"]["semantic_sha256"]
        and evidence["completed_stages"] == list(_REPORTS)
        and evidence["material_undistortion"]["status"] == "passed"
        and scene["scene"] == PROFILE and scene["schema"] == "esfo-topspin-scene-v1"
        and scene["status"] == "completed" and scene["first_failure"] is None
        and scene["resumed_stages"] == []
        and deps["colmap_binary_sha256"] == archive["colmap_binary_sha256"]
        and container["image_id"] == deps["image_id"]
        and container["schema"] == "esfo-topspin-container-attempt-v1"
        # The archived CLI issued the supervisor label before the synthetic
        # worker wrote its profile; the newer attempt uses the profile as label.
        and container["scene"] == (PROFILE if native else "synthetic-distorted-e1")
        and container["worker_argv"] == [
            "/opt/esfo-python/bin/python3.10", "-m", "scripts.run_topspin_distorted_fixture",
            "execute", "--image-id", deps["image_id"],
        ]
        and container["status"] == "completed"
        and container["outcome"] == "worker_exited_zero" and container["container_removed"] is True
        and math.isfinite(container["elapsed_s"]) and container["elapsed_s"] > 0
    )
    _require(good_evidence, "expected a complete pinned D-016 container result and evidence")
    if native:
        _require(deps.get("efast_implementation") == "native-cython"
                 and _SHA256.fullmatch(deps.get("efast_native_binary_sha256", "")) is not None
                 and re.fullmatch(r"sha256:[0-9a-f]{64}", deps["image_id"]) is not None
                 and re.fullmatch(r"[0-9a-f]{40}", code["git_revision"]) is not None
                 and _SHA256.fullmatch(code["source_tree_sha256"]) is not None
                 and deps["image_id"] != archive["image_id"]
                 and code["git_revision"] != archive["git_revision"],
                 "native run is not bound to a distinct Cython image/source revision and detector binary")

    files, configs = {}, {}
    upstream = None
    for index, (stage, record) in enumerate(zip(_REPORTS, scene["stages"], strict=True), start=1):
        cp_path = root / "stages" / f"{index:02d}_{stage}.stage.json"
        cp = _load(cp_path)
        fingerprint = make_stage_fingerprint(
            stage=stage, config=record["config"], input_identity=record["input_identity"],
            code_identity=code, dependencies=deps,
        )
        _require(cp["schema"] == STAGE_CHECKPOINT_SCHEMA and record["schema"] == STAGE_RECORD_SCHEMA
                 and cp["record"] == record and cp["record_sha256"] == canonical_hash(record)
                 and cp["fingerprint"] == record["fingerprint"] == fingerprint
                 and record["stage"] == stage and record["status"] == "completed"
                 and record["code_identity"] == code and record["dependencies"] == deps
                 and record["failure"] is None
                 and record["upstream_record_sha256"] == (upstream or {}).get("sha256"),
                 f"{stage}: invalid checkpoint or provenance chain")
        if upstream is not None:
            observed = record["input_identity"]["upstream_checkpoint"]
            _require(all(observed[k] == v for k, v in upstream.items()),
                     f"{stage}: prior checkpoint does not match input identity")
        else:
            _require(canonical_hash(record["input_identity"]) == evidence["fixture_semantic_sha256"],
                     "input: synthetic fixture identity changed")
        upstream = _identity(cp_path)
        configs[stage] = record["config"]
        stage_outputs = _outputs(record, root, stage, index)
        _require(not (files.keys() & stage_outputs.keys()), f"{stage}: repeated output labels")
        files.update(stage_outputs)
    _require(_REQUIRED.issubset(files), "required view, COLMAP, orbit or residual output is missing")
    reports = {key: _load(files[key][0]) for key in _REPORTS.values()}
    for stage, label in _REPORTS.items():
        scene_key = "colmap" if stage == "colmap_validate" else stage
        if scene_key not in {"colmap_execute", "scene_report"}:
            _require(scene["diagnostics"][scene_key] == {"status": "available", "value": reports[label]},
                     f"{stage}: scene report does not match its archived stage report")
    opt = reports["optimization"]
    _require(opt["matched_colmap_comparison"]["status"] == "available"
             and opt["orbit_reprojection"]["before_primary"]["status"] == "available"
             and opt["orbit_reprojection"]["after_primary"]["status"] == "available",
             "optimization: full paired and primary metrics required on this fixture")
    commands = reports["execution"].pop("commands")
    _require(len(commands) == 4 and all(cmd["returncode"] == 0 for cmd in commands),
             "COLMAP: expected four successful pinned commands")
    # Bind the fixed command argv without disclosing any path in it.
    reports["execution"]["command_plan_sha256"] = canonical_hash([cmd["argv"] for cmd in commands])
    return {
        "files": files, "reports": reports, "configs": configs,
        "semantic": evidence["fixture_semantic_sha256"],
        "correction": evidence["material_undistortion"], "deps": deps,
        "evidence_sha256": ids, "code": code, "guard": container,
    }


def _json_differences(a: Any, b: Any, field: str) -> list[dict]:
    if isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys():
        return [d for k in sorted(a) for d in _json_differences(a[k], b[k], f"{field}.{k}")]
    if canonical_hash(a) == canonical_hash(b):
        return []
    return [{"field": field, "python": a, "native": b}]


def _compare_npz(old: Path, new: Path) -> tuple[list[dict], int]:
    differences = []
    with np.load(old, allow_pickle=False) as a, np.load(new, allow_pickle=False) as b:
        if set(a.files) != set(b.files):
            differences.append({"field": "keys", "python": sorted(a.files), "native": sorted(b.files)})
        for key in sorted(set(a.files) & set(b.files)):
            left, right = a[key], b[key]
            if left.dtype != right.dtype or left.shape != right.shape:
                differences.append({"field": key, "python_dtype": left.dtype.str, "native_dtype": right.dtype.str,
                                    "python_shape": left.shape, "native_shape": right.shape})
            elif left.tobytes(order="C") != right.tobytes(order="C"):
                difference = {"field": key, "array_bytes_equal": False}
                if left.dtype.kind == "f" and np.isfinite(left).all() and np.isfinite(right).all():
                    difference["max_absolute_difference"] = float(np.max(np.abs(left - right), initial=0.0))
                differences.append(difference)
        return differences, len(set(a.files) & set(b.files))


def _db_tables(path: Path) -> dict[str, dict]:
    def field(value):
        if isinstance(value, bytes):
            return {"blob_sha256": hashlib.sha256(value).hexdigest(), "bytes": len(value)}
        return value

    result = {}
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as con:
        for table, key in _TABLES.items():
            rows = con.execute(f"SELECT * FROM {table} ORDER BY {key}")
            h = hashlib.sha256()
            count = 0
            for row in rows:
                h.update(bytes.fromhex(canonical_hash([field(item) for item in row])))
                count += 1
            result[table] = {"rows": count, "ordered_contents_sha256": h.hexdigest()}
    return result


def compare(python_root: Path, native_root: Path) -> dict:
    reference = _load(_ARCHIVE)
    a = _attempt(python_root, reference, native=False)
    b = _attempt(native_root, reference, native=True)
    def deps_without_engine(run):
        return {k: v for k, v in run["deps"].items() if k not in {
            "image_id", "efast_implementation", "efast_native_binary_sha256",
        }}

    def guard(run):
        return {k: run["guard"][k] for k in ("wall_limit_s", "memory_limit_bytes", "swap_limit_bytes")}

    diff = _json_differences(deps_without_engine(a), deps_without_engine(b), "dependencies")
    diff += _json_differences(a["code"]["fixture_harness"], b["code"]["fixture_harness"], "fixture_harness")
    diff += _json_differences(a["configs"], b["configs"], "method_config")
    diff += _json_differences(a["correction"], b["correction"], "material_undistortion")
    diff += _json_differences(a["reports"], b["reports"], "stage_reports")
    diff += _json_differences(guard(a), guard(b), "guard_limits")
    db = [_db_tables(x["files"]["database"][0]) for x in (a, b)]
    diff += _json_differences(*db, "sqlite_logical_tables")
    raw = {}
    for label in ("matches", *_COLMAP_MODELS):
        left, right = a["files"][label][1], b["files"][label][1]
        raw[label] = {"equal": left == right, "python": left, "native": right}
        diff += _json_differences(left, right, f"file.{label}")
    arrays = {}
    for label in _NPZ:
        changes, count = _compare_npz(a["files"][label][0], b["files"][label][0])
        arrays[label] = {"compared_arrays": count, "exact": not changes}
        diff.extend({**change, "field": f"array.{label}.{change['field']}"} for change in changes)
    opt = a["reports"]["optimization"]
    def run_identity(run):
        return {
            "revision": run["code"]["git_revision"],
            "source_tree_sha256": run["code"]["source_tree_sha256"],
            "image_id": run["deps"]["image_id"],
            "evidence_sha256": run["evidence_sha256"],
            "elapsed_s": run["guard"]["elapsed_s"],
            "verified_stage_outputs": len(run["files"]),
        }

    return {
        "schema": "esfo-native-e1-sidecar-comparison-v1",
        "status": "exact_match" if not diff else "different",
        "scope": "archived_python_vs_native_same_D016_synthetic_raw_input",
        "numeric_policy": "exact_JSON_values_and_NPZ_dtype_shape_and_bytes_no_tolerance",
        "excluded_from_equality": "runtime, provenance identifiers, log timing/hash, physical SQLite/NPZ encoding",
        "public_data_used": False, "scene_rerun_by_comparator": False,
        "fixture_semantic_sha256": a["semantic"], "limits": guard(a),
        "baseline": run_identity(a),
        "native": {**run_identity(b), "extension_sha256": b["deps"]["efast_native_binary_sha256"]},
        "archived_colmap_matches_and_models": raw, "npz_arrays": arrays,
        "sqlite_tables": db[0], "baseline_frontend": a["reports"]["frontend"],
        "baseline_colmap": a["reports"]["colmap"], "baseline_frequency": a["reports"]["frequency"],
        "baseline_optimization": {key: opt[key] for key in (
            "signed_frequency_hz", "factor_count", "initial_nonpositive_depth_count",
            "final_nonpositive_depth_count", "termination", "orbit_reprojection",
        )},
        "differences": diff,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python-attempt", type=Path, required=True)
    parser.add_argument("--native-attempt", type=Path, required=True)
    args = parser.parse_args()
    try:
        output = compare(args.python_attempt, args.native_attempt)
    except (KeyError, OSError, ValueError, sqlite3.Error) as exc:
        if isinstance(exc, OSError):
            message = f"cannot read required artifact (errno {exc.errno})"
        elif isinstance(exc, KeyError):
            message = f"required artifact field missing: {exc}"
        else:
            message = str(exc)
        print(json.dumps({"status": "unverified", "reason": message}, sort_keys=True))
        raise SystemExit(2) from None
    print(json.dumps(output, sort_keys=True, indent=2, allow_nan=False))
    if output["status"] != "exact_match":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
