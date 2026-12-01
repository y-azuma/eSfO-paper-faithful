"""Evaluate the E1 fixture adapter and distortion oracles without public data."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from esfo.colmap import IndexedView, undistort_points
from esfo.topspin_input import load_topspin_scene

REPOSITORY = Path(__file__).resolve().parents[1]
SCRIPT = REPOSITORY / "scripts" / "run_topspin_distorted_fixture.py"
SPEC = importlib.util.spec_from_file_location("run_topspin_distorted_fixture", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
fixture = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fixture)


def _csv_directory(root: Path, csv_text: str) -> Path:
    root.mkdir()
    (root / "events.csv").write_text(csv_text, encoding="ascii")
    (root / "calib.txt").write_text("220 200 100 100 0.006 0 0 0 0\n", encoding="ascii")
    (root / "meta.json").write_text(
        '{"event-camera": {"frame": {"width": 256, "height": 128}}}', encoding="ascii",
    )
    return root


def test_csv_calibration_adapter_preserves_timestamp_ties_and_exact_typed_values(tmp_path):
    source = _csv_directory(tmp_path / "source", "-41,7,8,1\n-41,2,3,0\n907,9,1,1\n")
    assert fixture.convert_synthetic_csv(source) == 3
    with np.load(source / "events.npz", allow_pickle=False) as events:
        assert list(events.files) == ["t", "x", "y", "p"]
        assert [events[name].dtype for name in events.files] == [
            np.int64, np.int16, np.int16, np.uint8,
        ]
        assert events["t"].tolist() == [-41, -41, 907]
        assert events["x"].tolist() == [7, 2, 9]
        assert events["y"].tolist() == [8, 3, 1]
        assert events["p"].tolist() == [1, 0, 1]


@pytest.mark.parametrize(("text", "message"), [
    ("t,x,y,p\n1,2,3,0\n", "expected integer"),
    ("1.0,2,3,0\n", "expected integer"),
    ("1,32768,3,0\n", "losslessly"),
    ("9223372036854775808,2,3,0\n", "losslessly"),
    ("1,2,3,255\n", "losslessly"),
    ("2,2,3,0\n1,3,4,0\n", "sorted"),
    ("1,256,3,0\n", "outside the sensor"),
])
def test_csv_adapter_rejects_invalid_schema_instead_of_casting_or_reordering(tmp_path, text, message):
    source = _csv_directory(tmp_path / "source", text)
    with pytest.raises(ValueError, match=message):
        fixture.convert_synthetic_csv(source)
    assert not (source / "events.npz").exists()


def test_prepare_and_verify_bind_frozen_nonzero_distortion_fixture(tmp_path, monkeypatch):
    # In production the runner uses python -m (or the in-image PYTHONPATH).
    # Scope the equivalent path to this test for the pytest console script.
    monkeypatch.syspath_prepend(str(REPOSITORY))
    directory = tmp_path / "fixture"
    manifest = fixture.prepare_fixture(directory)
    assert manifest["public_data_used"] is False
    assert manifest["input_files"]["events.csv"]["sha256"] == fixture.EVENTS_CSV_SHA256
    assert manifest["events_integer_sha256"] == fixture.EVENTS_INTEGER_SHA256
    assert manifest["lattice_integer_sha256"] == fixture.LATTICE_INTEGER_SHA256
    scene = fixture.verified_fixture(directory)
    assert "record_id" not in scene.input_identity
    assert scene.calibration.k1 == 0.006
    assert scene.width == 640 and scene.height == 482
    events = load_topspin_scene(scene)
    assert len(events) == fixture.EVENT_COUNT
    assert events.t_us[1] == events.t_us[0]  # real tied sensor timestamps
    with pytest.raises(ValueError, match="must be empty"):
        fixture.prepare_fixture(directory)
    # Updating an altered conversion's local manifest is not enough to bypass
    # the canonical typed integer event content hash.
    pixels = events.x.astype(np.int16)
    pixels[0] += 1
    np.savez(
        directory / "events.npz",
        t=events.t_us, x=pixels, y=events.y.astype(np.int16), p=events.p,
    )
    manifest["input_files"]["events.npz"] = fixture._identity(directory / "events.npz")
    (directory / "fixture.json").write_text(json.dumps(manifest), encoding="ascii")
    with pytest.raises(ValueError, match="differ from the frozen"):
        fixture.verified_fixture(directory)


def test_durable_observation_oracle_detects_ignored_distortion(tmp_path):
    raw, output = tmp_path / "input", tmp_path / "output"
    raw.mkdir()
    front = output / "work" / "02_frontend"
    front.mkdir(parents=True)
    center = np.asarray([[150, 100], [320, 240]])
    np.save(raw / "center_lattice.npy", np.stack((center, center)), allow_pickle=False)

    def report(xy):
        fixture.topspin_worker._write_views(front / "views.npz", (IndexedView(
            1, 1, 30.0, "window_000001.png", np.asarray([0, 1]), xy,
        ),))
        return fixture.verify_material_undistortion(raw, output)

    actual = report(undistort_points(center, fixture.CALIBRATION))
    assert actual["status"] == "passed"
    assert actual["observed_lattice_centers_corrected_by_at_least_0_05_px"] == 1
    assert actual["maximum_observed_undistortion_shift_px"] > 0.10
    assert report(center)["status"] == "failed"
