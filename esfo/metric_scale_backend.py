"""Run the unchanged COLMAP, FFT and orbit stages against a fixed metric-scale frontend.

This diagnostic is not the reference TOPSPIN worker and cannot change its defaults.
Run one condition per fresh bounded container; the host enforces wall time.
"""
from __future__ import annotations

import argparse
from contextlib import closing
import json
from pathlib import Path
import re
import shutil
import sqlite3
from typing import Any, Mapping

from .colmap import expected_raw_correspondence_count
from .pipeline import StageExecution
from .provenance import atomic_write_json, canonical_hash, file_identity
from .topspin_input import VerifiedTopspinScene, inspect_topspin_scene
from . import topspin_worker as worker
from .topspin_supervisor import assert_topspin_container_memory_limit

_SCENE = "hubble-diagonal-fast"
_SCALES = {"s": 1e-6, "ms": 1e-3, "us": 1.0}


def _db_counts(database: Path) -> dict:
    """Stream aggregate row counts from the terminal, successfully imported DB."""
    if (not database.is_file() or any(
        database.with_name(database.name + suffix).exists() for suffix in ("-wal", "-shm", "-journal")
    )):
        raise ValueError("missing or nonterminal COLMAP database")
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("PRAGMA trusted_schema=OFF")
        counts = {}
        for name in ("matches", "two_view_geometries"):
            row = db.execute(
                f"SELECT COUNT(*), COALESCE(SUM(rows>0),0), COALESCE(SUM(rows),0), "
                f"COALESCE(MAX(rows),0), COALESCE(SUM(rows>=15),0), COALESCE(SUM(rows>=25),0) FROM {name}"
            ).fetchone()
            counts[name] = dict(zip(
                ("recorded_pairs", "positive_pairs", "total_rows", "max_rows_per_pair",
                 "pairs_ge15", "pairs_ge25"), row, strict=True,
            ))
        missing, extra = db.execute("""
            SELECT
              (SELECT COUNT(*) FROM matches m LEFT JOIN two_view_geometries g USING(pair_id)
                 WHERE g.pair_id IS NULL),
              (SELECT COUNT(*) FROM two_view_geometries g LEFT JOIN matches m USING(pair_id)
                 WHERE m.pair_id IS NULL)
        """).fetchone()
    return {"raw": counts["matches"], "verified": counts["two_view_geometries"],
            "raw_pairs_missing_geometry_record": missing, "unexpected_geometry_pairs": extra}


def _bind(frontend: Path, scene: VerifiedTopspinScene):
    summary_path = frontend / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if (summary["schema"] != "esfo-fig7-metric-frontend-v1"
            or summary["scene"] != scene.scene_name or summary["unit"] not in _SCALES
            or summary["metric_units_per_us"] != _SCALES[summary["unit"]]
            or summary["input_identity_sha256"] != canonical_hash(scene.input_identity)):
        raise ValueError("metric condition or audited scene does not match frontend")
    views_path = frontend / "views.npz"
    view_sha = summary["artifacts"]["views"]["sha256"]
    if file_identity(views_path)["sha256"] != view_sha:
        raise ValueError("frontend views do not match digest")
    views = worker._read_views(views_path)
    if (len(views) != summary["logical_window_count"] or
            sum(len(v.track_ids) for v in views) != summary["observation_count"]):
        raise ValueError("frontend observation counts do not match views")
    raw_rows = expected_raw_correspondence_count(views)
    identity = {"input_identity_sha256": canonical_hash(scene.input_identity),
                "unit": summary["unit"], "metric_units_per_us": summary["metric_units_per_us"],
                "summary_sha256": canonical_hash(summary), "views_sha256": view_sha}

    def load_frontend(directory: Path) -> StageExecution:
        copied = directory / "views.npz"
        shutil.copyfile(views_path, copied)
        if file_identity(copied)["sha256"] != view_sha:
            raise ValueError("frontend views changed during handoff")
        report = directory / "frontend.json"
        atomic_write_json(report, summary)
        return StageExecution({"frontend": report, "views": copied}, identity)

    return load_frontend, identity, raw_rows, summary["observation_count"]


def run_metric_backend(
    scene: VerifiedTopspinScene, frontend: Path, output: Path, *,
    code: Mapping[str, Any], dependencies: Mapping[str, Any], colmap_executable: Path,
) -> dict:
    """Use the production stage graph with a hash-bound external frontend only."""
    load_frontend, identity, expected_rows, observations = _bind(frontend, scene)
    output.mkdir(parents=True, exist_ok=False)
    worker._run_topspin_stages(
        scene, output, code_identity=code, dependencies=dependencies,
        colmap_executable=colmap_executable, diagnostic_frontend=load_frontend,
        diagnostic_identity=identity,
    )
    # The file is normalized JSON even when the pipeline's in-memory result
    # contains immutable dataclasses or mapping proxies.
    result = json.loads((output / "scene_result.json").read_text(encoding="utf-8"))
    work = output / "work" / "03_colmap_execute"
    counts = None
    pair_stats_reason = None
    # A mapper log implies that matches_importer returned successfully. An empty
    # or partially filled DB after an earlier failure is NOT a measured zero.
    if (work / "logs" / "03_mapper.stderr.txt").is_file():
        counts = _db_counts(work / "database.db")
        if (counts["raw"]["total_rows"] != expected_rows or
                counts["raw_pairs_missing_geometry_record"] or counts["unexpected_geometry_pairs"]):
            pair_stats_reason = "imported_pairs_or_verification_incomplete"
    else:
        pair_stats_reason = "no_confirmed_completed_matches_import"
    front_limit = ("no_eq4_observations" if observations == 0 else
                   "no_shared_tracks_across_views" if expected_rows == 0 else None)
    report = {
        "schema": "esfo-fig7-metric-backend-v1", "scene": scene.scene_name,
        "frontend_identity": identity, "status": result["status"],
        "first_failure": result["first_failure"], "frontend_support_limit": front_limit,
        "expected_raw_correspondence_rows_from_track_membership": expected_rows,
        "pair_stats": counts, "pair_stats_limitation": pair_stats_reason,
        "orbit_accepted": result["status"] == "completed",
        "registered_model": result["diagnostics"]["colmap"],
        "stages": [{"stage": item["stage"], "status": item["status"]} for item in result["stages"]],
        "scene_result_sha256": file_identity(output / "scene_result.json")["sha256"],
        "code": dict(code), "dependencies": dict(dependencies),
    }
    atomic_write_json(output / "backend_summary.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", "--raw-root", type=Path, default=Path("/input/raw"))
    parser.add_argument("--archives", "--archive-root", type=Path, default=Path("/input/archives"))
    parser.add_argument("--frontend", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image-id", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", args.image_id):
        parser.error("expected immutable worker image ID")
    assert_topspin_container_memory_limit()
    code, dependencies = worker._runtime_identity(args.image_id)
    scene = inspect_topspin_scene(args.raw, args.archives, _SCENE)
    run_metric_backend(scene, args.frontend, args.output, code=code, dependencies=dependencies,
                       colmap_executable=worker._COLMAP_EXECUTABLE)


if __name__ == "__main__":
    main()
