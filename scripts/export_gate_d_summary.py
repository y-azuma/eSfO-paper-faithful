#!/usr/bin/env python3
"""Validate and sanitize the two preregistered Gate-D evidence manifests.

The raw evidence intentionally records absolute paths and complete commands.
Those fields are useful on the evidence host but unsuitable for a portable
repository artifact.  This exporter fails closed on the frozen Gate-D
contracts, then emits only method-relevant identities, counts, diagnostics,
resource measurements, and proof outcomes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence


INTEGRATED_SCHEMA = "esfo-gate-d-synthetic-proof-v1"
SCALE_SCHEMA = "esfo-gate-d-scale-manifest-v1"
SUMMARY_SCHEMA = "esfo-gate-d-evidence-summary-v1"
INTEGRATED_FIXTURE_HASH = (
    "499c760fa35a0a1ec00f824065337115eec421f54c8cf144809d47e7fb05566f"
)
HDBSCAN_FIXTURE_HASH = (
    "6e9bc65b0375506f96e69eb766c4b1384fca6f4e417e837f38445dfc85ee9263"
)
COLMAP_FIXTURE_HASH = (
    "f9dc9f77434273f8470a42988e815cfd032238d9d2cedb3ee35eb15bffdd1df6"
)
EXPECTED_STAGE_NAMES = (
    "input", "frontend", "colmap_execute", "colmap_validate",
    "frequency", "geometry", "optimization", "scene_report",
)
REQUIRED_DIAGNOSTICS = {
    "frontend": {
        "event_count", "corner_count", "density_kept_corner_count",
        "hdbscan_noise_count", "cluster_count", "track_count",
        "observation_count", "merged_track_count",
        "temporally_overlapping_cluster_pair_count",
        "temporally_overlapping_track_count",
        "hdbscan_repeat_labels_equal",
    },
    "colmap": {
        "logical_window_count", "registered_window_count",
        "unregistered_window_count", "registered_window_ratio",
        "all_pairs_image_pair_count", "raw_correspondence_row_count",
        "verified_inlier_row_count", "mapped_track_count",
        "split_track_count", "merged_track_count",
        "uninitialized_track_count", "excluded_track_union_count",
    },
    "geometry": {
        "temporal_total_pair_count", "temporal_eligible_pair_count",
        "temporal_excluded_pair_count", "temporal_max_phase_gap_rad",
    },
    "frequency": {
        "frequency_hz", "peak_bin", "peak_power",
        "frequency_resolution_hz", "zero_positive_power",
    },
    "factors": {
        "total_factor_count", "registered_window_factor_count",
        "unregistered_window_factor_count", "registered_factor_ratio",
        "retained_colmap_track_factor_count",
        "absent_colmap_track_factor_count",
        "missing_track_window_pair_count",
    },
    "optimization": {
        "factor_count", "initial_nonpositive_depth_count",
        "final_nonpositive_depth_count", "signed_radius",
        "signed_frequency_hz",
    },
}


def _fail(message: str) -> None:
    raise ValueError(message)


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        _fail(f"{name} must be an object")
    return value


def _sequence(value: Any, name: str) -> Sequence[Any]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        _fail(f"{name} must be an array")
    return value


def _require_equal(actual: Any, expected: Any, name: str) -> None:
    if actual != expected:
        _fail(f"{name} must be {expected!r}, observed {actual!r}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _load(path: str | Path) -> tuple[dict[str, Any], str]:
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        _fail(f"{path} must contain a JSON object")
    return payload, _sha256(path)


def _clean_code_identity(payload: Mapping[str, Any], name: str) -> dict[str, str]:
    identity = _mapping(payload.get("code_identity"), f"{name}.code_identity")
    _require_equal(identity.get("git_dirty"), False, f"{name}.git_dirty")
    revision = identity.get("git_revision")
    source_hash = identity.get("source_tree_sha256")
    if not isinstance(revision, str) or len(revision) != 40:
        _fail(f"{name}.git_revision must be a 40-character commit")
    if not isinstance(source_hash, str) or len(source_hash) != 64:
        _fail(f"{name}.source_tree_sha256 must be SHA-256")
    return {"git_revision": revision, "source_tree_sha256": source_hash}


def _sidecar_identity(value: Any, name: str) -> dict[str, Any]:
    source = _mapping(value, name)
    labels = source.get("labels", {})
    if not isinstance(labels, Mapping):
        labels = {}
    normalized = {
        "image_id": source.get("image_id"),
        "colmap_version": source.get("colmap_version"),
        "version_label": source.get("version_label") or labels.get(
            "org.opencontainers.image.version"
        ),
        "revision": source.get("revision") or source.get("colmap_tag_commit")
        or labels.get("org.opencontainers.image.revision"),
        "colmap_binary_sha256": source.get("colmap_binary_sha256"),
        "help_sha256": source.get("help_sha256"),
    }
    missing = [field for field, item in normalized.items() if not item]
    if missing:
        _fail(f"{name} lacks {missing}")
    return normalized


def _validate_diagnostics(value: Any) -> dict[str, Any]:
    diagnostics = _mapping(value, "integrated.scene.scene_diagnostics")
    for section_name, required in REQUIRED_DIAGNOSTICS.items():
        section = _mapping(
            diagnostics.get(section_name),
            f"integrated diagnostics {section_name}",
        )
        missing = sorted(required - set(section))
        if missing:
            _fail(f"integrated diagnostics {section_name} lacks {missing}")
    optimization = diagnostics["optimization"]
    _require_equal(
        optimization.get("final_nonpositive_depth_count"), 0,
        "integrated final non-positive-depth count",
    )
    if diagnostics["factors"].get("total_factor_count") != optimization.get(
        "factor_count"
    ):
        _fail("integrated factor and optimizer counts disagree")
    return dict(diagnostics)


def _measurement(value: Any, name: str, expected_method: str) -> dict[str, Any]:
    measurement = _mapping(value, name)
    _require_equal(
        measurement.get("measurement_method"), expected_method,
        f"{name}.measurement_method",
    )
    _require_equal(measurement.get("platform"), "Linux", f"{name}.platform")
    _require_equal(measurement.get("returncode"), 0, f"{name}.returncode")
    _require_equal(measurement.get("timed_out"), False, f"{name}.timed_out")
    for field in ("wall_time_s", "peak_rss_bytes", "sample_interval_ms"):
        value_at_field = measurement.get(field)
        if (isinstance(value_at_field, bool)
                or not isinstance(value_at_field, (int, float))
                or value_at_field <= 0):
            _fail(f"{name}.{field} must be positive")
    return {
        "measurement_method": measurement["measurement_method"],
        "platform": measurement["platform"],
        "sample_interval_ms": measurement["sample_interval_ms"],
        "wall_time_s": measurement["wall_time_s"],
        "peak_rss_bytes": measurement["peak_rss_bytes"],
    }


def build_summary(
    integrated: Mapping[str, Any],
    scale: Mapping[str, Any],
    *,
    integrated_sha256: str,
    scale_sha256: str,
) -> dict[str, Any]:
    """Fail closed on Gate-D invariants and return a path-free summary."""

    _require_equal(integrated.get("schema"), INTEGRATED_SCHEMA, "integrated schema")
    _require_equal(integrated.get("status"), "passed", "integrated status")
    _require_equal(integrated.get("public_data_used"), False, "integrated public-data flag")
    fixture = _mapping(integrated.get("fixture"), "integrated.fixture")
    _require_equal(fixture.get("hash"), INTEGRATED_FIXTURE_HASH, "integrated fixture hash")
    for field, expected in (
        ("profile", "canonical-sidecar"), ("event_count", 414_721),
        ("phase_count", 128), ("point_count", 120),
    ):
        _require_equal(fixture.get(field), expected, f"integrated fixture {field}")

    colmap = _mapping(integrated.get("colmap"), "integrated.colmap")
    for field, expected in (
        ("mode", "sidecar"), ("sidecar_executed", True),
        ("fixture_only", False), ("reference_evidence_eligible", True),
        ("noncanonical_reasons", []),
    ):
        _require_equal(colmap.get(field), expected, f"integrated colmap {field}")
    integrated_sidecar = _sidecar_identity(
        colmap.get("sidecar_identity"), "integrated sidecar identity",
    )

    for proof_name in ("partial_resume", "full_resume", "failure_proof"):
        proof = _mapping(integrated.get(proof_name), f"integrated.{proof_name}")
        _require_equal(proof.get("proved"), True, f"integrated {proof_name} proof")
    full_resume = _mapping(integrated["full_resume"], "integrated.full_resume")
    for field in (
        "record_hashes_equal", "output_hashes_equal", "checkpoint_hashes_equal",
    ):
        _require_equal(full_resume.get(field), True, f"integrated full_resume {field}")

    stages = _sequence(integrated.get("stage_records"), "integrated.stage_records")
    stage_names = tuple(
        _mapping(stage, "integrated stage record").get("stage") for stage in stages
    )
    _require_equal(stage_names, EXPECTED_STAGE_NAMES, "integrated stage sequence")
    for stage in stages:
        _require_equal(stage.get("status"), "completed", f"stage {stage.get('stage')} status")

    scene = _mapping(integrated.get("scene"), "integrated.scene")
    for field, expected in (
        ("status", "passed"), ("public_data_used", False),
        ("fixture_hash", INTEGRATED_FIXTURE_HASH),
        ("reference_evidence_eligible", True), ("first_failure", None),
    ):
        _require_equal(scene.get(field), expected, f"integrated scene {field}")
    diagnostics = _validate_diagnostics(scene.get("scene_diagnostics"))
    reprojection = _mapping(
        scene.get("reprojection_report"), "integrated.scene.reprojection_report",
    )
    integrated_code = _clean_code_identity(integrated, "integrated")

    _require_equal(scale.get("schema"), SCALE_SCHEMA, "scale schema")
    _require_equal(scale.get("status"), "passed", "scale status")
    _require_equal(scale.get("public_data_used"), False, "scale public-data flag")
    _require_equal(
        scale.get("reference_evidence_eligible"), True,
        "scale reference-evidence eligibility",
    )
    scale_code = _clean_code_identity(scale, "scale")
    _require_equal(scale_code, integrated_code, "Gate-D code identity")

    hdbscan = _mapping(_mapping(scale.get("hdbscan"), "scale.hdbscan").get("worker"), "scale.hdbscan.worker")
    for field, expected in (
        ("fixture_hash", HDBSCAN_FIXTURE_HASH), ("event_count", 168_960),
        ("requested_cluster_count", 32), ("result_cluster_count", 32),
        ("noise_count", 0), ("whole_sequence", True),
        ("external_chunking", False), ("external_subsampling", False),
        ("external_approximation", False),
    ):
        _require_equal(hdbscan.get(field), expected, f"scale HDBSCAN {field}")
    hdbscan_measurement = _measurement(
        scale["hdbscan"].get("measurement"), "scale HDBSCAN measurement",
        "linux_proc_process_tree_sampled",
    )

    injection = _mapping(scale.get("colmap_injection"), "scale.colmap_injection")
    injection_worker = _mapping(injection.get("worker"), "scale.colmap_injection.worker")
    expected_pairs = 8_128
    expected_rows = 4_161_536
    for field, expected in (
        ("fixture_hash", COLMAP_FIXTURE_HASH), ("view_count", 128),
        ("track_count", 512), ("all_pairs_image_pair_count", expected_pairs),
        ("raw_correspondence_row_count", expected_rows),
        ("whole_sequence", True), ("external_chunking", False),
        ("external_subsampling", False), ("external_approximation", False),
        ("includes_geometric_verification", False), ("includes_mapper", False),
    ):
        _require_equal(injection_worker.get(field), expected, f"scale injection {field}")
    injection_measurement = _measurement(
        injection.get("measurement"), "scale injection measurement",
        "linux_proc_process_tree_sampled",
    )

    importer = _mapping(scale.get("actual_matches_importer"), "scale.actual_matches_importer")
    for field, expected in (
        ("fixture_hash", COLMAP_FIXTURE_HASH), ("view_count", 128),
        ("track_count", 512), ("all_pairs_image_pair_count", expected_pairs),
        ("raw_correspondence_row_count", expected_rows),
        ("verified_pair_count", expected_pairs),
        ("verified_inlier_row_count", expected_rows),
        ("whole_sequence", True), ("external_chunking", False),
        ("external_subsampling", False), ("external_approximation", False),
        ("includes_geometric_verification", True), ("includes_mapper", False),
    ):
        _require_equal(importer.get(field), expected, f"scale importer {field}")
    importer_measurement = _measurement(
        importer.get("measurement"), "scale importer measurement",
        "linux_container_proc_process_tree_sampled",
    )
    scale_sidecar = _sidecar_identity(
        importer.get("sidecar_identity"), "scale sidecar identity",
    )
    _require_equal(scale_sidecar, integrated_sidecar, "Gate-D sidecar identity")

    hardware = _mapping(scale.get("hardware"), "scale.hardware")
    hardware_fields = (
        "platform", "cpu_model", "physical_core_count", "logical_cpu_count",
        "mem_total_bytes", "source",
    )
    missing_hardware = [field for field in hardware_fields if hardware.get(field) is None]
    if missing_hardware:
        _fail(f"scale hardware lacks {missing_hardware}")

    return {
        "schema": SUMMARY_SCHEMA,
        "status": "candidate_passed_pending_independent_review",
        "public_data_used": False,
        "raw_evidence": {
            "integrated_manifest_sha256": integrated_sha256,
            "scale_manifest_sha256": scale_sha256,
        },
        "code_identity": integrated_code,
        "integrated": {
            "fixture": dict(fixture),
            "sidecar_identity": integrated_sidecar,
            "stages": list(stage_names),
            "partial_resume_proved": True,
            "full_resume_proved": True,
            "failure_stop_proved": True,
            "failure_injected_stage": integrated["failure_proof"].get("injected_stage"),
            "scene_diagnostics": diagnostics,
            "reprojection_report": dict(reprojection),
        },
        "scale": {
            "hardware": {field: hardware[field] for field in hardware_fields},
            "hdbscan": {
                "fixture_hash": hdbscan["fixture_hash"],
                "event_count": hdbscan["event_count"],
                "cluster_count": hdbscan["result_cluster_count"],
                "noise_count": hdbscan["noise_count"],
                "labels_sha256": hdbscan.get("labels_sha256"),
                "measurement": hdbscan_measurement,
            },
            "auxiliary_raw_sqlite": {
                "fixture_hash": injection_worker["fixture_hash"],
                "view_count": injection_worker["view_count"],
                "track_count": injection_worker["track_count"],
                "pair_count": injection_worker["all_pairs_image_pair_count"],
                "raw_correspondence_row_count": injection_worker["raw_correspondence_row_count"],
                "measurement": injection_measurement,
            },
            "actual_matches_importer": {
                "fixture_hash": importer["fixture_hash"],
                "view_count": importer["view_count"],
                "track_count": importer["track_count"],
                "pair_count": importer["verified_pair_count"],
                "raw_correspondence_row_count": importer["raw_correspondence_row_count"],
                "verified_inlier_row_count": importer["verified_inlier_row_count"],
                "measurement": importer_measurement,
            },
            "sidecar_identity": scale_sidecar,
        },
    }


def _contains_host_path(value: Any) -> bool:
    if isinstance(value, Mapping):
        return any(
            key in {"path", "argv", "executable", "stdout_path", "stderr_path"}
            or _contains_host_path(item)
            for key, item in value.items()
        )
    if isinstance(value, list):
        return any(_contains_host_path(item) for item in value)
    return isinstance(value, str) and value.startswith("/")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--integrated-manifest", required=True)
    parser.add_argument("--scale-manifest", required=True)
    parser.add_argument("--output", required=True)
    arguments = parser.parse_args()
    integrated, integrated_hash = _load(arguments.integrated_manifest)
    scale, scale_hash = _load(arguments.scale_manifest)
    summary = build_summary(
        integrated, scale,
        integrated_sha256=integrated_hash,
        scale_sha256=scale_hash,
    )
    if _contains_host_path(summary):
        _fail("sanitized summary unexpectedly contains a path or command")
    output = Path(arguments.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(summary, sort_keys=True, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
