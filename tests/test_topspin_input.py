from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from esfo import topspin_input as topspin
from esfo.provenance import canonical_hash


SCENE = "camera-diagonal-slow"
STAMP = "2026-11-24T01:00:00+00:00"


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def _identity(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    return {"size_bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    raw_root = tmp_path / "raw"
    archive_root = tmp_path / "archives"
    directory = raw_root / SCENE
    directory.mkdir(parents=True)
    archive_root.mkdir()

    archive = archive_root / f"{SCENE}.tar.gz"
    archive_bytes = b"synthetic archive bytes for checksum-only fixture"
    archive.write_bytes(archive_bytes)
    archive_md5 = hashlib.md5(archive_bytes, usedforsecurity=False).hexdigest()
    np.savez(
        directory / "events.npz",
        t=np.asarray([81_900, 81_900, 88_300], dtype=np.int64),
        x=np.asarray([5, 4, 2], dtype=np.int16),
        y=np.asarray([2, 3, 2], dtype=np.int16),
        p=np.asarray([0, 1, 1], dtype=np.uint8),
    )
    (directory / "calib.txt").write_text(
        "1100 1000 641 361 -0.3 0.2 -0.01 0.01 0", encoding="utf-8",
    )
    (directory / "meta.json").write_text(
        '{"event-camera":{"frame":{"width":1280,"height":720}}}',
        encoding="utf-8",
    )
    marker = {
        "scene": SCENE,
        "record_id": topspin.TOPSPIN_RECORD_ID,
        "record_url": topspin.TOPSPIN_RECORD_URL,
        "schema_version": 2,
        "converter_schema": 2,
        "archive_filename": archive.name,
        "archive_size_bytes": len(archive_bytes),
        "expected_md5": archive_md5,
        "actual_md5": archive_md5,
        "verified": True,
        "verified_at_utc": STAMP,
        "event_count": 3,
        "output_files": {
            path.name: _identity(path) for path in directory.iterdir()
        },
    }
    _write_json(directory / ".topspin_provenance.json", marker)
    entries = {
        name: {
            "scene": name, "archive_filename": f"{name}.tar.gz",
            "archive_size_bytes": 1, "expected_md5": "0" * 32,
        }
        for name in topspin.TOPSPIN_SCENES
    }
    entries[SCENE] = {
        **{key: value for key, value in marker.items()
           if key not in {"record_id", "record_url", "schema_version"}},
        "events_npz": f"{SCENE}/events.npz",
        "verification_status": "archive_md5_verified",
    }
    fingerprint = canonical_hash({
        "id": topspin.TOPSPIN_RECORD_ID,
        "files": sorted(
            (entry["archive_filename"], entry["archive_size_bytes"],
             f"md5:{entry['expected_md5']}")
            for entry in entries.values()
        ),
    })
    monkeypatch.setattr(topspin, "TOPSPIN_RECORD_FINGERPRINT_SHA256", fingerprint)
    _write_json(raw_root / "acquisition_audit.json", {
        "record_id": topspin.TOPSPIN_RECORD_ID,
        "record_url": topspin.TOPSPIN_RECORD_URL,
        "record_fingerprint_sha256": fingerprint,
        "schema_version": 2,
        "converter_schema": 2,
        "generated_at_utc": STAMP,
        "scenes": entries,
    })
    return raw_root, archive_root, directory


def _resign_local_output(raw_root: Path, directory: Path, name: str) -> None:
    # Preserve the published archive hash but simulate an audited conversion
    # giving schema-invalid output. Content validation must still fail.
    marker_path = directory / ".topspin_provenance.json"
    marker = _read_json(marker_path)
    marker["output_files"][name] = _identity(directory / name)
    _write_json(marker_path, marker)
    audit_path = raw_root / "acquisition_audit.json"
    audit = _read_json(audit_path)
    audit["scenes"][SCENE]["output_files"] = marker["output_files"]
    _write_json(audit_path, audit)


def test_inspection_and_load_preserve_ties_and_authenticate_inputs(inputs, monkeypatch):
    raw, archives, _ = inputs
    with monkeypatch.context() as local:
        def no_npz(*args, **kwargs):
            pytest.fail("inspection must not decode event arrays")
        local.setattr(topspin.np, "load", no_npz)
        scene = topspin.inspect_topspin_scene(raw, archives, SCENE)
    assert (scene.width, scene.height, scene.event_count) == (1280, 720, 3)
    assert scene.calibration.fx == 1100 and scene.calibration.k1 == -0.3
    identity = scene.input_identity
    assert identity["timestamp_unit"] == "us"
    assert identity["source"]["license"] == "CC-BY-4.0"
    assert identity["source"]["version_doi"] == "10.5281/zenodo.10884694"
    assert identity["archive"]["md5"] == hashlib.md5(
        (archives / f"{SCENE}.tar.gz").read_bytes(), usedforsecurity=False,
    ).hexdigest()
    assert identity["calibration"]["fx"] == 1100
    assert identity["object"] == "camera"
    assert identity["view"] == "diagonal"
    assert identity["speed_category"] == "slow"
    identity["converted_files"].clear()
    assert set(scene.input_identity["converted_files"]) == {
        "calib.txt", "events.npz", "meta.json",
    }

    events = topspin.load_topspin_scene(scene)
    assert events.t_us.tolist() == [81_900, 81_900, 88_300]
    assert events.x.tolist() == [5, 4, 2]
    assert events.y.tolist() == [2, 3, 2]
    assert events.p.tolist() == [0, 1, 1]
    assert events.to_relative_ms().duration_ms == 6.4
    assert not events.t_us.flags.writeable


def test_complete_inventory_and_frozen_review_subset():
    assert len(set(topspin.TOPSPIN_SCENES)) == 72
    assert set(topspin.TOPSPIN_REVIEW_SCENES) <= set(topspin.TOPSPIN_SCENES)
    assert topspin.TOPSPIN_REVIEW_SCENES == (
        "camera-diagonal-slow", "hubble-perpendicular-med", "tdrs-sideon-fast",
    )


@pytest.mark.parametrize("attack", ["removed_scene", "changed_size", "changed_md5"])
def test_inventory_pinning_detects_drift_even_with_unchanged_fingerprint_field(inputs, attack):
    raw, archives, _ = inputs
    path = raw / "acquisition_audit.json"
    payload = _read_json(path)
    other = "tdrs-sideon-fast"
    if attack == "removed_scene":
        del payload["scenes"][other]
    elif attack == "changed_size":
        payload["scenes"][other]["archive_size_bytes"] += 1
    else:
        payload["scenes"][other]["expected_md5"] = "1" * 32
    _write_json(path, payload)
    with pytest.raises(ValueError, match="inventory"):
        topspin.inspect_topspin_scene(raw, archives, SCENE)


def test_archive_checksum_even_if_converter_only_reused_marker(inputs):
    raw, archives, _ = inputs
    path = raw / "acquisition_audit.json"
    payload = _read_json(path)
    payload["scenes"][SCENE]["verification_status"] = "verified_marker"
    _write_json(path, payload)
    topspin.inspect_topspin_scene(raw, archives, SCENE)
    archive = archives / f"{SCENE}.tar.gz"
    archive.write_bytes(b"X" * archive.stat().st_size)
    with pytest.raises(ValueError, match="archive size/MD5"):
        topspin.inspect_topspin_scene(raw, archives, SCENE)


def test_converter_marker_and_output_cannot_drift(inputs):
    raw, archives, directory = inputs
    marker_path = directory / ".topspin_provenance.json"
    original = _read_json(marker_path)
    _write_json(marker_path, {**original, "event_count": 4})
    with pytest.raises(ValueError, match="marker mismatch"):
        topspin.inspect_topspin_scene(raw, archives, SCENE)
    _write_json(marker_path, original)
    calibration = directory / "calib.txt"
    calibration.write_bytes(calibration.read_bytes().replace(b"1000", b"1001"))
    with pytest.raises(ValueError, match="output identity mismatch.*calib"):
        topspin.inspect_topspin_scene(raw, archives, SCENE)


def test_symlinked_event_and_invalid_scene_are_rejected(inputs):
    raw, archives, directory = inputs
    with pytest.raises(ValueError, match="unknown TOPSPIN scene"):
        topspin.inspect_topspin_scene(raw, archives, "../camera-diagonal-slow")
    events = directory / "events.npz"
    moved = events.rename(directory.parent / "outside.npz")
    events.symlink_to(moved)
    with pytest.raises(ValueError, match="symlinked TOPSPIN file"):
        topspin.inspect_topspin_scene(raw, archives, SCENE)


def test_load_rehashes_npz_after_inspection(inputs):
    raw, archives, directory = inputs
    scene = topspin.inspect_topspin_scene(raw, archives, SCENE)
    path = directory / "events.npz"
    raw_bytes = path.read_bytes()
    path.write_bytes(raw_bytes[:-1] + bytes([raw_bytes[-1] ^ 1]))
    with pytest.raises(ValueError, match="changed since provenance inspection"):
        topspin.load_topspin_scene(scene)


@pytest.mark.parametrize(
    "change, message",
    [
        ("bad_dtype", "wrong dtype"),
        ("bad_length", "wrong dtype, shape or count"),
        ("extra_member", "exactly t, x, y, p"),
        ("object", "Object arrays cannot be loaded"),
        ("unsorted", "never reordered"),
        ("time_overflow", "timestamp span"),
        ("invalid_polarity", "polarity"),
        ("out_of_sensor", "lies outside"),
    ],
)
def test_load_rejects_structurally_invalid_events_with_matching_local_hashes(
    inputs, change, message,
):
    raw, archives, directory = inputs
    path = directory / "events.npz"
    with np.load(path, allow_pickle=False) as source:
        data = {name: source[name] for name in source.files}
    if change == "bad_dtype":
        data["x"] = data["x"].astype(np.int32)
    elif change == "bad_length":
        data["y"] = data["y"][:-1]
    elif change == "extra_member":
        data["other"] = data["x"]
    elif change == "object":
        data["p"] = data["p"].astype(object)
    elif change == "unsorted":
        data["t"] = data["t"][::-1]
    elif change == "time_overflow":
        info = np.iinfo(np.int64)
        data["t"] = np.asarray([info.min, 0, info.max], dtype=np.int64)
    elif change == "invalid_polarity":
        data["p"][1] = 2
    elif change == "out_of_sensor":
        data["x"][1] = 1280
    np.savez(path, **data)
    _resign_local_output(raw, directory, "events.npz")
    scene = topspin.inspect_topspin_scene(raw, archives, SCENE)
    with pytest.raises(ValueError, match=message):
        topspin.load_topspin_scene(scene)


def test_meta_and_calibration_are_strict_even_with_valid_output_hashes(inputs):
    raw, archives, directory = inputs
    meta = directory / "meta.json"
    original = meta.read_bytes()
    meta.write_bytes(b'{"event-camera":{"frame":{"width":1280,"width":640,"height":720}}}')
    _resign_local_output(raw, directory, "meta.json")
    with pytest.raises(ValueError, match="duplicate JSON field"):
        topspin.inspect_topspin_scene(raw, archives, SCENE)
    meta.write_bytes(original)
    _resign_local_output(raw, directory, "meta.json")
    calibration = directory / "calib.txt"
    calibration.write_bytes(calibration.read_bytes().replace(b"1000", b"nan"))
    _resign_local_output(raw, directory, "calib.txt")
    with pytest.raises(ValueError, match="invalid calibration"):
        topspin.inspect_topspin_scene(raw, archives, SCENE)
