from __future__ import annotations

import json
import sys

import numpy as np
import pytest

from esfo.provenance import file_identity
from esfo.topspin_reprojection import KEY_COLUMNS, SCOPE
from scripts.report_topspin_review import _matched, main, report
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
    assert snapshot["schema"] == "esfo-topspin-review-report-v1" and snapshot["scope"] == "review"
    assert snapshot["scene_order"] == list(TOPSPIN_REVIEW_SCENES)
    assert set(snapshot["figure_scope"]) == {"track_age", "fig10"}
    assert snapshot["metric_scene_counts"] == {"track_age": 0, "fig10_style_matched_reprojection": 0}
    assert str(tmp_path) not in json.dumps(snapshot)
    assert [file_identity(path) for path in (ledger_path, summary_path)] == identities

    ledger["scenes"][TOPSPIN_REVIEW_SCENES[1]]["status"] = "running"
    _write_json(ledger_path, ledger)
    with pytest.raises(ValueError, match="ledger and persisted summary must match"):
        report(tmp_path, allow_partial=True)


def test_figure7_report_is_explicit_and_uses_a_separate_denominator(tmp_path, monkeypatch, capsys):
    scene = "hubble-diagonal-fast"
    ledger = {
        "schema": BATCH_SCHEMA, "scope": "figure7", "scene_order": [scene],
        "scenes": {scene: {"status": "running"}},
        "code_identity": {"git_revision": "a" * 40, "source_tree_sha256": "b" * 64,
                          "git_dirty": False},
        "image_id": "sha256:" + "c" * 64,
    }
    _write_json(tmp_path / "ledger.json", ledger)
    _write_json(tmp_path / "summary.json", summarize_ledger(ledger))

    with pytest.raises(ValueError, match="fixed review scope"):
        report(tmp_path, allow_partial=True)
    with pytest.raises(ValueError, match="report scope must be review or figure7"):
        report(tmp_path, allow_partial=True, scope="full")
    with pytest.raises(ValueError, match="figure7 is not terminal"):
        report(tmp_path, scope="figure7")

    monkeypatch.setattr(sys, "argv", ["report", "--run-root", str(tmp_path),
                                    "--allow-partial", "--scope", "figure7"])
    main()
    captured = capsys.readouterr()
    snapshot = json.loads(captured.out)
    assert snapshot == report(tmp_path, allow_partial=True, scope="figure7")
    assert snapshot["schema"] == "esfo-topspin-figure7-report-v1" and snapshot["scope"] == "figure7"
    assert snapshot["partial"] and snapshot["scene_denominator"] == 1 and snapshot["scene_order"] == [scene]
    assert "not the paper's plotted revolution or a quantitative reproduction" in snapshot["figure_scope"]["fig7"]
    assert str(tmp_path) not in captured.out


@pytest.fixture
def matched_archive(tmp_path):
    relative = "work/07_optimization"
    folder = tmp_path / relative
    folder.mkdir(parents=True)
    metadata_path, arrays_path = folder / "optimization.json", folder / "matched_reprojection.npz"
    metadata = {
        "schema": "esfo-topspin-paired-reprojection-v1", "scope": SCOPE, "status": "available",
        "key_columns": list(KEY_COLUMNS), "matched_observation_count": 2,
        "residual_count_per_method": 2, "selected_colmap_observation_count": 3, "d009_factor_count": 5,
        "final_nonpositive_depth_count": 0, "invalid_colmap_projection_count": 0,
    }
    keys = np.array([[1, 2, 3, 4, 5], [1, 2, 6, 7, 8]], dtype=np.int64)

    def write_arrays(key_columns):
        np.savez(arrays_path, keys=key_columns, observed_xy=np.zeros((2, 2)),
                 colmap_residual_xy=np.array([[3., 4.], [0., 0.]]),
                 orbit_residual_xy=np.array([[0., 0.], [0., 2.]]))

    def output_record():
        return {"output_files": {key: {**file_identity(path), "path": f"/output/{relative}/{path.name}"}
                                 for key, path in (("optimization", metadata_path),
                                                   ("matched_reprojection", arrays_path))}}

    def write_metadata(**updates):
        _write_json(metadata_path, {"matched_colmap_comparison": {**metadata, **updates}})

    write_arrays(keys)
    write_metadata()
    return keys, write_arrays, write_metadata, output_record


def test_matched_residuals_share_a_hashed_and_unique_denominator(tmp_path, matched_archive):
    keys, write_arrays, _, output_record = matched_archive
    record = output_record()
    residuals = _matched(tmp_path.resolve(), record)
    assert residuals["matched_observation_count"] == 2
    assert residuals["selected_colmap_observation_count"] == 3
    assert residuals["d009_factor_count"] == 5
    assert residuals["matched_fraction_of_selected_colmap_observations"] == pytest.approx(2 / 3)
    assert residuals["matched_fraction_of_d009_factors"] == pytest.approx(2 / 5)
    assert residuals["colmap"]["mean_px"] == 2.5
    assert residuals["orbit_after"]["mean_px"] == 1.0

    write_arrays(np.repeat(keys[:1], 2, axis=0))
    with pytest.raises(ValueError, match="file identity differs"):
        _matched(tmp_path.resolve(), record)
    with pytest.raises(ValueError, match="common observation denominator"):
        _matched(tmp_path.resolve(), output_record())


@pytest.mark.parametrize(("field", "invalid"), [
    ("selected_colmap_observation_count", 1), ("selected_colmap_observation_count", 3.0),
    ("d009_factor_count", 0), ("d009_factor_count", True), ("residual_count_per_method", 2.0),
])
def test_matched_export_rejects_invalid_population_counts(tmp_path, matched_archive, field, invalid):
    _, _, write_metadata, output_record = matched_archive
    write_metadata(**{field: invalid})
    with pytest.raises(ValueError, match="common observation denominator"):
        _matched(tmp_path.resolve(), output_record())


def test_unavailable_matched_residuals_keep_existing_fields(tmp_path):
    relative = "work/07_optimization/optimization.json"
    path = tmp_path / relative
    path.parent.mkdir(parents=True)
    _write_json(path, {"matched_colmap_comparison": {
        "status": "unavailable", "reason": "final_nonpositive_depth", "value": None,
    }})
    stage = {"output_files": {"optimization": {**file_identity(path), "path": f"/output/{relative}"}}}
    assert _matched(tmp_path.resolve(), stage) == {
        "status": "unavailable", "reason": "final_nonpositive_depth", "value": None,
    }
