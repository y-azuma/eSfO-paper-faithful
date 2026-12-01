"""Emit a read-only, path-free report of the fixed TOPSPIN review."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from typing import Any

import numpy as np

from esfo.evaluation import summarize_residuals
from esfo.provenance import canonical_hash, file_identity
from esfo.stages import STAGE_CHECKPOINT_SCHEMA, STAGE_RECORD_SCHEMA, make_stage_fingerprint
from esfo.topspin_reprojection import KEY_COLUMNS, SCOPE
from scripts.run_topspin import _STAGES, _checkpoint_path, _finalize_scene, _read_object, summarize_ledger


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


def _matched(worker: Path, optimization: dict[str, Any]) -> dict[str, Any]:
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
    if (type(count) is not int or count <= 0 or count != metadata["residual_count_per_method"]
            or count > min(metadata["selected_colmap_observation_count"], metadata["d009_factor_count"])
            or keys.dtype != np.int64 or keys.shape != (count, len(KEY_COLUMNS))
            or np.any(keys < 0) or np.unique(keys, axis=0).shape[0] != count
            or any(a.dtype != np.float64 or a.shape != (count, 2) or not np.all(np.isfinite(a))
                   for a in (observed, colmap, orbit))):
        raise ValueError("archived residuals violate the common observation denominator")
    return {
        "status": "available", "scope": SCOPE, "matched_observation_count": count,
        "colmap": vars(summarize_residuals(colmap)), "orbit_after": vars(summarize_residuals(orbit)),
        "artifact": identity,
    }


def report(run_root: Path, *, allow_partial: bool = False) -> dict[str, Any]:
    root = run_root.resolve(strict=True)
    ledger_path, summary_path = (_regular(root / name) for name in ("ledger.json", "summary.json"))
    ledger_id, summary_id = (file_identity(path) for path in (ledger_path, summary_path))
    ledger, summary = _read_object(ledger_path), _read_object(summary_path)
    if canonical_hash(summary) != canonical_hash(summarize_ledger(ledger)) or summary["scope"] != "review":
        raise ValueError("ledger and persisted summary must match the fixed review scope")
    if not summary["terminal"] and not allow_partial:
        raise ValueError("review is not terminal; use --allow-partial for a snapshot")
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
            item["track_age"] = _track_ages(worker, checkpoints.get("frontend"))
            item["fig10_style_matched_reprojection"] = (
                _matched(worker, checkpoints["optimization"])
                if status == "completed" and item["container_cleanup_confirmed"]
                else _unavailable("no_verified_successful_reconstruction")
            )
        scenes[scene] = item
    _verified(ledger_path, ledger_id)
    _verified(summary_path, summary_id)
    return {
        "schema": "esfo-topspin-review-report-v1", "scope": "review", "terminal": summary["terminal"],
        "partial": not summary["terminal"], "scene_denominator": summary["scene_denominator"],
        "scene_order": summary["scene_order"], "status_counts": summary["status_counts"],
        "failure_counts": summary["failure_counts"], "scenes": scenes,
        "code_identity": {k: code[k] for k in ("git_dirty", "git_revision", "source_tree_sha256")},
        "image_id": summary["image_id"],
        "ledger": _without_paths(ledger_id), "summary": _without_paths(summary_id),
        "dataset_attribution": summary["dataset_attribution"],
        "figure_scope": {"track_age": "exploratory last minus first associated corner; not continuous visibility",
                         "fig10": "exploratory matched residuals on the same pixels; not external accuracy"},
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
    args = parser.parse_args()
    try:
        result = report(args.run_root, allow_partial=args.allow_partial)
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(2, f"eSfO TOPSPIN review report: {error}\n")


if __name__ == "__main__":
    main()
