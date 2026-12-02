from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from esfo.colmap import Calibration
from esfo.data import EventSequence
from esfo.screw_line import project_screw_line
from scripts import render_topspin_screw_line as render
from scripts.run_topspin import BATCH_SCHEMA, summarize_ledger


SCENE = "hubble-diagonal-fast"
ROTATION = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], dtype=float)
CALIBRATION = Calibration(10, 10, 4, 4, 0, 0, 0, 0, 0)


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    raw, archives, run, destination = (
        tmp_path / name for name in ("raw", "archives", "run", "diagnostic")
    )
    worker = run / "scenes" / SCENE / "worker"
    worker.mkdir(parents=True)
    row = {"status": "failed", "first_failure": {"code": "no_verified_pairs"},
           "blocks_next_scene": False}
    ledger = {"schema": BATCH_SCHEMA, "scope": "figure7", "scene_order": [SCENE],
              "scenes": {SCENE: row},
              "code_identity": {"git_revision": "1" * 40, "git_dirty": False},
              "image_id": "sha256:" + "2" * 64}

    def persist():
        (run / "ledger.json").write_text(json.dumps(ledger), encoding="utf-8")
        (run / "summary.json").write_text(json.dumps(summarize_ledger(ledger)), encoding="utf-8")
    persist()
    monkeypatch.setattr(render, "_finalize_scene", lambda *_: row)
    return row, worker, persist, (run, SCENE, raw, archives, destination)


def test_failed_scene_emits_only_an_unavailable_record(inputs, monkeypatch):
    _, _, _, args = inputs
    monkeypatch.setattr(render, "inspect_topspin_scene",
                        lambda *_: pytest.fail("failed run does not load events"))
    result = render.render_saved_scene(*args)
    assert result["reason"] == "no_verified_successful_reconstruction"
    assert result["image"] is None
    assert [p.name for p in args[-1].iterdir()] == ["screw_line.json"]
    with pytest.raises(FileExistsError):
        render.render_saved_scene(*args)


def test_output_cannot_be_written_inside_verified_input(inputs):
    _, _, _, (run, name, raw, archives, _) = inputs
    with pytest.raises(ValueError, match="separate"):
        render.render_saved_scene(run, name, raw, archives, run / "new-output")


def test_render_checks_input_binding_and_draws_rectified_pixels(inputs, monkeypatch):
    cv2 = pytest.importorskip("cv2")
    row, worker, persist, args = inputs
    row.update(status="completed", signed_frequency_hz=0.5, first_failure=None)
    persist()
    scene = SimpleNamespace(width=9, height=9, input_identity={"paper_fixture": True},
                            calibration=CALIBRATION)
    record = {"input": {"input_identity": {"paper_fixture": False}}, "optimization": {}}
    monkeypatch.setattr(render, "inspect_topspin_scene", lambda *_: scene)
    monkeypatch.setattr(render, "_checkpoints", lambda *_: record)
    with pytest.raises(ValueError, match="differs"):
        render.render_saved_scene(*args)
    assert not args[-1].exists()
    record["input"]["input_identity"] = scene.input_identity
    params = worker / "parameters.npz"
    np.savez(params, R0=ROTATION, signed_radius=1.0)
    monkeypatch.setattr(render, "_verified_stage_output", lambda *_: (params, {"test": True}))
    events = EventSequence.from_arrays(t_us=[0, 1], x=[1, 1], y=[1, 1], p=[0, 1], width=9, height=9)
    monkeypatch.setattr(render, "load_topspin_scene", lambda *_: events)
    result = render.render_saved_scene(*args)
    assert result["status"] == "available" and result["background"]["event_count"] == 2
    assert result["background"]["events_outside_canvas_after_rounding"] == 0
    assert result["coordinate_frame"] == "fixed_K_undistorted_pixel_centers"
    png = cv2.imread(str(args[-1] / "screw_line.png"))
    assert png.shape == (9, 9, 3)
    assert png[4, 4, 2] > png[4, 4, 1]
    assert png[1, 1].tolist() == [255, 255, 255]
    assert project_screw_line(CALIBRATION.camera_matrix, ROTATION, 1.0, width=9, height=9).status == "available"


def test_overlay_counts_outside_events_by_multiplicity():
    pytest.importorskip("cv2")
    calibration = Calibration(4, 4, 4, 4, -0.15, 0, 0, 0, 0)
    events = EventSequence.from_arrays(t_us=[0, 1, 2], x=[0, 0, 3], y=[4, 4, 3],
                                       p=[0, 1, 1], width=9, height=9)
    axis = project_screw_line(calibration.camera_matrix, ROTATION, 1.0, width=9, height=9)
    _, metadata = render.render_event_overlay(events, calibration, axis)
    assert metadata["events_outside_canvas_after_rounding"] == 2
