"""Load complete, provenance-verified TOPSPIN scenes for the reference path.

The pinned Zenodo inventory authenticates archive sizes and checksums.
Acquisition metadata separately binds the locally converted output bytes.
This module verifies that chain without downloading, re-converting, cropping,
sorting, or loading any calibration/labels from an experiment manifest.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
import hashlib
import json
import os
from pathlib import Path
import re
import stat
from types import MappingProxyType
from typing import Any, BinaryIO
from zipfile import BadZipFile

import numpy as np

from .colmap import Calibration, parse_calibration_text
from .data import EventSequence
from .provenance import canonical_hash


TOPSPIN_RECORD_ID = 10884694
TOPSPIN_RECORD_URL = "https://zenodo.org/api/records/10884694"
TOPSPIN_RECORD_FINGERPRINT_SHA256 = (
    "c97ac90550208bd2225f9d116016cd188b9f9037638ee2c608a376de8f6208e7"
)
TOPSPIN_ATTRIBUTION = MappingProxyType({
    "creators": ("Ethan Elms", "Yasir Latif", "Tae Ha Park", "Tat-Jun Chin"),
    "dataset": "TOPSPIN",
    "record_url": "https://zenodo.org/records/10884694",
    "version_doi": "10.5281/zenodo.10884694",
    "concept_doi": "10.5281/zenodo.10884693",
    "license": "CC-BY-4.0",
    "license_url": "https://creativecommons.org/licenses/by/4.0/",
    "input_transformation": "lossless events.csv-to-events.npz conversion",
})
TOPSPIN_SCENES = tuple(sorted(
    f"{object_name}-{view}-{speed}"
    for object_name in ("camera", "controller", "hubble", "soho", "switch", "tdrs")
    for view in ("diagonal", "perpendicular", "sideon", "topdown")
    for speed in ("slow", "med", "fast")
))
TOPSPIN_REVIEW_SCENES = (
    "camera-diagonal-slow", "hubble-perpendicular-med", "tdrs-sideon-fast",
)

_CONVERTER_SCHEMA = 2
_AUDIT_FILE = "acquisition_audit.json"
_MARKER_FILE = ".topspin_provenance.json"
_OUTPUT_FILES = ("calib.txt", "events.npz", "meta.json")
_EVENT_DTYPES = {
    "t": np.dtype(np.int64), "x": np.dtype(np.int16),
    "y": np.dtype(np.int16), "p": np.dtype(np.uint8),
}


@dataclass(frozen=True)
class VerifiedTopspinScene:
    """Frozen scene metadata and input identities, without event arrays."""

    scene_name: str
    width: int
    height: int
    calibration: Calibration
    event_count: int
    events_path: Path
    _identity_json: str

    @property
    def input_identity(self) -> dict[str, Any]:
        """Return a detached JSON object suitable for a checkpoint fingerprint."""

        return json.loads(self._identity_json)


def _scope_file(root: Path, *children: str) -> Path:
    path = root.joinpath(*children)
    if path.resolve() != path or not path.is_file():
        raise ValueError(f"missing, nonregular or symlinked TOPSPIN file: {path}")
    return path


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON field {key!r}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"invalid JSON constant {value}")


def _json_object(raw: bytes, label: str) -> dict[str, Any]:
    try:
        result = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_strict_object,
            parse_constant=_reject_constant,
        )
    except (UnicodeError, ValueError) as error:
        raise ValueError(f"invalid TOPSPIN {label}: {error}") from error
    return _object(result, label)


def _object(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"TOPSPIN {label} must be a JSON object")
    return value


def _positive_int(value: Any, label: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"TOPSPIN {label} must be a positive integer")
    return value


def _hex(value: Any, length: int, label: str) -> str:
    if not isinstance(value, str) or re.fullmatch(f"[0-9a-f]{{{length}}}", value) is None:
        raise ValueError(f"TOPSPIN {label} must be a lowercase hex digest")
    return value


def _utc_time(value: Any, label: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"TOPSPIN {label} must be an ISO-8601 UTC time")
    # The schema-2 converter uses datetime.isoformat() with an explicit offset.
    # Admit the equivalent trailing Z spelling on Python 3.10 as well.
    try:
        parsed = datetime.fromisoformat(value.removesuffix("Z") + "+00:00"
                                        if value.endswith("Z") else value)
    except ValueError as error:
        raise ValueError(f"TOPSPIN {label} must be an ISO-8601 UTC time") from error
    if parsed.utcoffset() != timedelta(0):
        raise ValueError(f"TOPSPIN {label} must have a UTC offset")
    return value


def _stamp(stream: BinaryIO) -> tuple[int, int, int, int, int]:
    state = os.fstat(stream.fileno())
    if not stat.S_ISREG(state.st_mode):
        raise ValueError("TOPSPIN input stream must be a regular file")
    return state.st_dev, state.st_ino, state.st_size, state.st_mtime_ns, state.st_ctime_ns


def _stream_identity(stream: BinaryIO, *, archive: bool = False) -> dict[str, Any]:
    before = _stamp(stream)
    sha256 = hashlib.sha256()
    # Zenodo supplies legacy MD5 as the published archive checksum. SHA-256
    # independently records the actual bytes used in this run identity.
    md5 = hashlib.md5(usedforsecurity=False) if archive else None
    for block in iter(lambda: stream.read(1 << 20), b""):
        sha256.update(block)
        if md5 is not None:
            md5.update(block)
    if _stamp(stream) != before:
        raise ValueError("TOPSPIN file changed during verification")
    identity = {"size_bytes": before[2], "sha256": sha256.hexdigest()}
    if md5 is not None:
        identity["md5"] = md5.hexdigest()
    return identity


def _small_file(path: Path) -> tuple[bytes, dict[str, Any]]:
    with path.open("rb") as stream:
        before = _stamp(stream)
        raw = stream.read()
        if _stamp(stream) != before:
            raise ValueError(f"TOPSPIN file changed during verification: {path.name}")
    return raw, {"size_bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def _read_audit(raw_root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    raw, identity = _small_file(_scope_file(raw_root, _AUDIT_FILE))
    audit = _json_object(raw, _AUDIT_FILE)
    if (
        audit.get("record_id") != TOPSPIN_RECORD_ID
        or type(audit.get("record_id")) is not int
        or audit.get("record_url") != TOPSPIN_RECORD_URL
        or audit.get("schema_version") != _CONVERTER_SCHEMA
        or type(audit.get("schema_version")) is not int
        or audit.get("converter_schema") != _CONVERTER_SCHEMA
        or type(audit.get("converter_schema")) is not int
    ):
        raise ValueError("TOPSPIN acquisition audit has the wrong record or schema")
    scenes = _object(audit.get("scenes"), "acquisition scenes")
    if set(scenes) != set(TOPSPIN_SCENES):
        raise ValueError("TOPSPIN acquisition audit must enumerate the complete 72-scene inventory")

    files = []
    for name in TOPSPIN_SCENES:
        entry = _object(scenes[name], f"acquisition entry for {name}")
        suffix = f"{name}.tar.gz"
        if entry.get("scene") != name or entry.get("archive_filename") != suffix:
            raise ValueError(f"TOPSPIN acquisition scene/archive name mismatch: {name}")
        size = _positive_int(entry.get("archive_size_bytes"), f"{name} archive size")
        expected_md5 = _hex(entry.get("expected_md5"), 32, f"{name} expected_md5")
        files.append((suffix, size, f"md5:{expected_md5}"))
    reconstructed = canonical_hash({"id": TOPSPIN_RECORD_ID, "files": sorted(files)})
    if (
        audit.get("record_fingerprint_sha256") != TOPSPIN_RECORD_FINGERPRINT_SHA256
        or reconstructed != TOPSPIN_RECORD_FINGERPRINT_SHA256
    ):
        raise ValueError("TOPSPIN acquisition archive inventory does not match pinned Zenodo record")
    _utc_time(audit.get("generated_at_utc"), "acquisition generation time")
    return audit, identity


def _validate_marker(
    marker: dict[str, Any], entry: dict[str, Any], scene_name: str,
) -> tuple[int, dict[str, Any]]:
    if (
        marker.get("record_id") != TOPSPIN_RECORD_ID
        or type(marker.get("record_id")) is not int
        or marker.get("record_url") != TOPSPIN_RECORD_URL
        or marker.get("schema_version") != _CONVERTER_SCHEMA
        or type(marker.get("schema_version")) is not int
        or marker.get("converter_schema") != _CONVERTER_SCHEMA
        or type(marker.get("converter_schema")) is not int
        or entry.get("converter_schema") != _CONVERTER_SCHEMA
        or type(entry.get("converter_schema")) is not int
        or marker.get("verified") is not True
        or entry.get("verified") is not True
        or entry.get("verification_status") not in ("archive_md5_verified", "verified_marker")
        or entry.get("events_npz") != f"{scene_name}/events.npz"
    ):
        raise ValueError(f"TOPSPIN acquisition or scene marker is not schema-2 verified: {scene_name}")
    for key in (
        "scene", "archive_filename", "archive_size_bytes", "actual_md5",
        "expected_md5", "event_count", "verified_at_utc", "output_files",
    ):
        if marker.get(key) != entry.get(key):
            raise ValueError(f"TOPSPIN acquisition/scene marker mismatch: {scene_name} {key}")
    if entry["actual_md5"] != entry["expected_md5"]:
        raise ValueError(f"TOPSPIN recorded archive MD5 mismatch: {scene_name}")
    _positive_int(marker["archive_size_bytes"], f"{scene_name} marked archive size")
    event_count = _positive_int(entry["event_count"], f"{scene_name} event count")
    _positive_int(marker["event_count"], f"{scene_name} marked event count")
    _utc_time(entry["verified_at_utc"], f"{scene_name} acquisition time")
    outputs = _object(entry["output_files"], f"{scene_name} output_files")
    if set(outputs) != set(_OUTPUT_FILES):
        raise ValueError(f"TOPSPIN derived file set differs from schema 2: {scene_name}")
    for name, value in outputs.items():
        identity = _object(value, f"{scene_name} {name} identity")
        if set(identity) != {"sha256", "size_bytes"}:
            raise ValueError(f"TOPSPIN malformed output identity: {scene_name} {name}")
        _hex(identity["sha256"], 64, f"{scene_name} {name} SHA-256")
        _positive_int(identity["size_bytes"], f"{scene_name} {name} size")
        _positive_int(marker["output_files"][name]["size_bytes"], f"{name} marked size")
    return event_count, outputs


def inspect_topspin_scene(
    raw_root: str | Path, archive_root: str | Path, scene_name: str,
) -> VerifiedTopspinScene:
    """Verify one archive and converted input without allocating event arrays.

    Complete audit inventory is mandatory even in the fixed review subset.
    Byte-wise verification is streamed; neither archive is extracted nor NPZ
    arrays decoded. Keep this step inside the scene's resource boundary when
    measuring end-to-end execution.
    """

    if scene_name not in TOPSPIN_SCENES:
        raise ValueError(f"unknown TOPSPIN scene: {scene_name!r}")
    raw_root = Path(raw_root).resolve()
    archive_root = Path(archive_root).resolve()
    audit, audit_identity = _read_audit(raw_root)
    entry = audit["scenes"][scene_name]
    marker_raw, marker_identity = _small_file(_scope_file(raw_root, scene_name, _MARKER_FILE))
    marker = _json_object(marker_raw, _MARKER_FILE)
    event_count, expected_outputs = _validate_marker(marker, entry, scene_name)

    archive_path = _scope_file(archive_root, f"{scene_name}.tar.gz")
    with archive_path.open("rb") as stream:
        archive = _stream_identity(stream, archive=True)
    if archive["size_bytes"] != entry["archive_size_bytes"] or archive["md5"] != entry["expected_md5"]:
        raise ValueError(f"TOPSPIN archive size/MD5 differs from pinned inventory: {scene_name}")

    small_files = {}
    event_path = _scope_file(raw_root, scene_name, "events.npz")
    for name in _OUTPUT_FILES:
        if name == "events.npz":
            with event_path.open("rb") as stream:
                observed = _stream_identity(stream)
        else:
            payload, observed = _small_file(_scope_file(raw_root, scene_name, name))
            small_files[name] = payload
        if observed != expected_outputs[name]:
            raise ValueError(f"TOPSPIN converted output identity mismatch: {scene_name} {name}")

    meta = _json_object(small_files["meta.json"], "meta.json")
    camera = _object(meta.get("event-camera"), "meta.json event-camera")
    frame = _object(camera.get("frame"), "meta.json event-camera.frame")
    width = _positive_int(frame.get("width"), "sensor width")
    height = _positive_int(frame.get("height"), "sensor height")
    try:
        calibration = parse_calibration_text(small_files["calib.txt"].decode("utf-8"))
    except ValueError as error:
        raise ValueError(f"TOPSPIN invalid calibration: {scene_name}: {error}") from error
    object_name, view, speed = scene_name.split("-")
    identity = {
        "schema": "esfo-topspin-verified-input-v1",
        "source": dict(TOPSPIN_ATTRIBUTION),
        "record_id": TOPSPIN_RECORD_ID,
        "record_inventory_sha256": TOPSPIN_RECORD_FINGERPRINT_SHA256,
        "converter_schema": _CONVERTER_SCHEMA,
        "scene": scene_name,
        "object": object_name,
        "view": view,
        "speed_category": speed,
        "archive": {"filename": archive_path.name, **archive},
        "acquisition_audit": {
            **audit_identity, "generated_at_utc": audit["generated_at_utc"],
        },
        "scene_marker": {**marker_identity, "verified_at_utc": entry["verified_at_utc"]},
        "converted_files": expected_outputs,
        "timestamp_unit": "us",
        "event_count": event_count,
        "width": width,
        "height": height,
        "calibration": asdict(calibration),
    }
    return VerifiedTopspinScene(
        scene_name, width, height, calibration, event_count, event_path,
        json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False),
    )


def load_topspin_scene(scene: VerifiedTopspinScene) -> EventSequence:
    """Decode only the audited NPZ, keeping every event and source-order tie."""

    if not isinstance(scene, VerifiedTopspinScene):
        raise TypeError("scene must be a VerifiedTopspinScene")
    expected = scene.input_identity["converted_files"]["events.npz"]
    try:
        with scene.events_path.open("rb") as stream:
            before = _stamp(stream)
            if _stream_identity(stream) != expected:
                raise ValueError("events.npz identity changed since provenance inspection")
            stream.seek(0)
            with np.load(stream, allow_pickle=False) as archive:
                if len(archive.files) != len(_EVENT_DTYPES) or set(archive.files) != set(_EVENT_DTYPES):
                    raise ValueError("events.npz must contain exactly t, x, y, p")
                arrays = []
                for name, dtype in _EVENT_DTYPES.items():
                    data = archive[name]
                    if (
                        data.dtype != dtype or data.ndim != 1
                        or data.size != scene.event_count or data.size == 0
                    ):
                        raise ValueError(f"events.npz {name} has the wrong dtype, shape or count")
                    arrays.append(data)
            if _stamp(stream) != before:
                raise ValueError("events.npz changed while loading")
    except (OSError, EOFError, BadZipFile, TypeError, ValueError) as error:
        raise ValueError(f"TOPSPIN scene {scene.scene_name}: {error}") from error

    t_us, x, y, p = arrays
    if np.any(t_us[1:] < t_us[:-1]):
        raise ValueError("TOPSPIN timestamps must be sorted; events are never reordered")
    # Prevent overflow in the reference front end's integer subtraction,
    # without rejecting a valid signed time origin.
    if int(t_us[-1]) - int(t_us[0]) > np.iinfo(np.int64).max:
        raise ValueError("TOPSPIN timestamp span exceeds the reference int64 time domain")
    return EventSequence(t_us, x, y, p, scene.width, scene.height)


__all__ = [
    "TOPSPIN_ATTRIBUTION", "TOPSPIN_RECORD_FINGERPRINT_SHA256",
    "TOPSPIN_RECORD_ID", "TOPSPIN_RECORD_URL", "TOPSPIN_REVIEW_SCENES",
    "TOPSPIN_SCENES", "VerifiedTopspinScene", "inspect_topspin_scene",
    "load_topspin_scene",
]
