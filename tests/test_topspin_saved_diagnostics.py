from __future__ import annotations

from contextlib import closing
import json
import sqlite3
import struct

import pytest

from esfo.colmap import image_ids_to_pair_id
from esfo.provenance import file_identity
from scripts.report_topspin_review import _frontend_counts, _saved_colmap_diagnostics


def _record(worker, data, files):
    return {
        "diagnostics": data,
        "output_files": {name: {**file_identity(path), "path": "/output/" + str(path.relative_to(worker))}
                         for name, path in files.items()},
    }


@pytest.fixture
def artifacts(tmp_path):
    worker = tmp_path.resolve()
    frontend = worker / "work/02_frontend/frontend.json"
    frontend.parent.mkdir(parents=True)
    counts = {"event_count": 200, "corner_count": 100, "density_kept_corner_count": 70,
              "hdbscan_noise_count": 4, "cluster_count": 28, "track_count": 16,
              "observation_count": 33, "merged_track_count": 10,
              "temporally_overlapping_cluster_pair_count": 4,
              "temporally_overlapping_track_count": 3, "logical_window_count": 3}
    frontend.write_text(json.dumps(counts), encoding="utf-8")
    front_record = _record(worker, counts, {"frontend": frontend})

    database = worker / "work/03_colmap_execute/database.db"
    matches = database.with_name("all_pairs.txt")
    database.parent.mkdir()
    geometries = (
        (1, 2, [(i, i) for i in range(16)], [(i, i) for i in range(15)], 2),
        (1, 3, [(2, 0)], [], 1),
    )
    with closing(sqlite3.connect(database)) as connection, connection:
        connection.executescript(
            "CREATE TABLE images(image_id INTEGER PRIMARY KEY, name TEXT);"
            "CREATE TABLE keypoints(image_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB);"
            "CREATE TABLE matches(pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB);"
            "CREATE TABLE two_view_geometries(pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, "
            "data BLOB, config INTEGER);",
        )
        for image, count in enumerate((16, 16, 1), start=1):
            connection.execute("INSERT INTO images VALUES (?, ?)", (image, f"window_{image:06d}.png"))
            connection.execute("INSERT INTO keypoints VALUES (?, ?, ?, ?)", (image, count, 2, bytes(count * 8)))
        blocks = []
        for left, right, raw, verified, config in geometries:
            pair_id = image_ids_to_pair_id(left, right)
            blob = lambda entries: b"".join(struct.pack("<II", *pair) for pair in entries)
            connection.execute("INSERT INTO matches VALUES (?, ?, ?, ?)", (pair_id, len(raw), 2, blob(raw)))
            connection.execute("INSERT INTO two_view_geometries VALUES (?, ?, ?, ?, ?)",
                               (pair_id, len(verified), 2, blob(verified) or None, config))
            blocks.append(f"window_{left:06d}.png window_{right:06d}.png\n"
                          + "".join(f"{a} {b}\n" for a, b in raw) + "\n")
    matches.write_text("".join(blocks), encoding="ascii")
    return worker, frontend, front_record, matches, database


def test_completed_frontend_diagnostics_are_checkpoint_linked(artifacts):
    worker, frontend, record, _, _ = artifacts
    report = _frontend_counts(worker, record)
    assert report["scope"] == "checkpoint_verified_frontend"
    assert report["value"] == record["diagnostics"]
    assert report["artifact"]["sha256"] == file_identity(frontend)["sha256"]
    record["diagnostics"]["corner_count"] += 1
    with pytest.raises(ValueError, match="differs from completed checkpoint"):
        _frontend_counts(worker, record)


@pytest.mark.parametrize("checkpointed", [False, True])
def test_saved_match_counts_are_path_free_and_read_only(artifacts, checkpointed):
    worker, frontend, record, matches, database = artifacts
    before = {path: file_identity(path) for path in (matches, database)}
    files_before = set(worker.rglob("*"))
    stage = _record(worker, {}, {"matches": matches, "database": database}) if checkpointed else None
    result = _saved_colmap_diagnostics(worker, _frontend_counts(worker, record), stage, cleanup_confirmed=True)
    assert result["scope"] == ("checkpoint_linked_saved_artifacts" if checkpointed
                               else "forensic_uncheckpointed_saved_artifacts")
    assert result["status"] == "available"
    assert result["value"] == {"raw_pair_count": 2, "raw_correspondence_row_count": 17,
                               "max_raw_rows_per_pair": 16, "verified_inlier_row_count": 15,
                               "two_view_configuration_pair_counts": {1: 1, 2: 1}}
    assert result["artifacts"]["database"]["sha256"] == before[database]["sha256"]
    assert str(worker) not in json.dumps(result)
    assert before == {path: file_identity(path) for path in (matches, database)}
    assert files_before == set(worker.rglob("*"))


@pytest.mark.parametrize("corruption", ["geometry_gap", "wrong_db_row", "unfinished_block", "journal"])
def test_partial_or_malformed_artifact_is_not_counted_as_zero(artifacts, corruption):
    worker, _, record, matches, database = artifacts
    if corruption == "unfinished_block":
        matches.write_bytes(matches.read_bytes()[:-1])
    elif corruption == "journal":
        database.with_name("database.db-journal").touch()
    else:
        with closing(sqlite3.connect(database)) as connection, connection:
            pair = image_ids_to_pair_id(1, 3)
            if corruption == "geometry_gap":
                connection.execute("DELETE FROM two_view_geometries WHERE pair_id=?", (pair,))
            else:
                connection.execute("UPDATE matches SET data=? WHERE pair_id=?", (struct.pack("<II", 4, 0), pair))
    result = _saved_colmap_diagnostics(worker, _frontend_counts(worker, record), None, cleanup_confirmed=True)
    assert result == {"status": "unavailable", "reason": "saved_colmap_artifact_invalid_or_incomplete", "value": None}


def test_missing_and_symlinked_artifacts_are_unavailable(artifacts):
    worker, _, record, matches, database = artifacts
    frontend = _frontend_counts(worker, record)
    assert _saved_colmap_diagnostics(worker, frontend, None, cleanup_confirmed=False)["reason"] == (
        "container_cleanup_not_confirmed"
    )
    moved = matches.rename(matches.with_suffix(".archived"))
    assert _saved_colmap_diagnostics(worker, frontend, None, cleanup_confirmed=True)["reason"] == (
        "saved_colmap_artifact_missing"
    )
    matches.symlink_to(moved)
    assert _saved_colmap_diagnostics(worker, frontend, None, cleanup_confirmed=True)["reason"] == (
        "saved_colmap_artifact_not_readable"
    )
