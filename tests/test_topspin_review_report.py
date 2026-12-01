from __future__ import annotations

import json

import numpy as np
import pytest

from esfo.provenance import file_identity
from esfo.topspin_reprojection import KEY_COLUMNS, SCOPE
from scripts.report_topspin_review import _matched, report
from scripts.run_topspin import BATCH_SCHEMA, TOPSPIN_REVIEW_SCENES, summarize_ledger


def _write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def test_incomplete_review_requires_explicit_opt_in_and_consistent_ledger(tmp_path):
    scenes = {scene: {"status": "pending"} for scene in TOPSPIN_REVIEW_SCENES}
    scenes[TOPSPIN_REVIEW_SCENES[0]]["status"] = "running"
    ledger = {
        "schema": BATCH_SCHEMA, "scope": "review", "scene_order": list(scenes), "scenes": scenes,
        "code_identity": {"git_revision": "a" * 40, "source_tree_sha256": "b" * 64,
                          "git_dirty": False},
        "image_id": "sha256:" + "c" * 64,
    }
    ledger_path, summary_path = (tmp_path / name for name in ("ledger.json", "summary.json"))
    _write_json(ledger_path, ledger)
    _write_json(summary_path, summarize_ledger(ledger))
    identities = [file_identity(path) for path in (ledger_path, summary_path)]

    with pytest.raises(ValueError, match="not terminal"):
        report(tmp_path)
    snapshot = report(tmp_path, allow_partial=True)
    assert snapshot["partial"] and snapshot["scene_denominator"] == 3
    assert snapshot["metric_scene_counts"] == {"track_age": 0, "fig10_style_matched_reprojection": 0}
    assert str(tmp_path) not in json.dumps(snapshot)
    assert [file_identity(path) for path in (ledger_path, summary_path)] == identities

    ledger["scenes"][TOPSPIN_REVIEW_SCENES[1]]["status"] = "running"
    _write_json(ledger_path, ledger)
    with pytest.raises(ValueError, match="ledger and persisted summary must match"):
        report(tmp_path, allow_partial=True)


def test_matched_residuals_share_a_hashed_and_unique_denominator(tmp_path):
    relative = "work/07_optimization"
    folder = tmp_path / relative
    folder.mkdir(parents=True)
    metadata_path, arrays_path = folder / "optimization.json", folder / "matched_reprojection.npz"
    _write_json(metadata_path, {"matched_colmap_comparison": {
        "schema": "esfo-topspin-paired-reprojection-v1", "scope": SCOPE, "status": "available",
        "key_columns": list(KEY_COLUMNS), "matched_observation_count": 2,
        "residual_count_per_method": 2, "selected_colmap_observation_count": 3, "d009_factor_count": 2,
        "final_nonpositive_depth_count": 0, "invalid_colmap_projection_count": 0,
    }})
    keys = np.array([[1, 2, 3, 4, 5], [1, 2, 6, 7, 8]], dtype=np.int64)

    def write_arrays(key_columns):
        np.savez(arrays_path, keys=key_columns, observed_xy=np.zeros((2, 2)),
                 colmap_residual_xy=np.array([[3., 4.], [0., 0.]]),
                 orbit_residual_xy=np.array([[0., 0.], [0., 2.]]))

    def output_record():
        return {"output_files": {key: {**file_identity(path), "path": f"/output/{relative}/{path.name}"}
                                 for key, path in (("optimization", metadata_path),
                                                   ("matched_reprojection", arrays_path))}}

    write_arrays(keys)
    record = output_record()
    residuals = _matched(tmp_path.resolve(), record)
    assert residuals["matched_observation_count"] == 2
    assert residuals["colmap"]["mean_px"] == 2.5
    assert residuals["orbit_after"]["mean_px"] == 1.0

    write_arrays(np.repeat(keys[:1], 2, axis=0))
    with pytest.raises(ValueError, match="file identity differs"):
        _matched(tmp_path.resolve(), record)
    with pytest.raises(ValueError, match="common observation denominator"):
        _matched(tmp_path.resolve(), output_record())
