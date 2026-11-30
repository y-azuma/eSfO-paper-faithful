from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "export_gate_d_summary.py"


def _module():
    spec = importlib.util.spec_from_file_location("export_gate_d_summary", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _diagnostics(module):
    return {
        section: {field: 0 for field in fields}
        for section, fields in module.REQUIRED_DIAGNOSTICS.items()
    }


def _sidecar():
    return {
        "image_id": "sha256:" + "1" * 64,
        "colmap_version": "3.9.1",
        "version_label": "3.9.1",
        "revision": "e" * 40,
        "colmap_binary_sha256": "2" * 64,
        "help_sha256": "3" * 64,
    }


def _measurement(method):
    return {
        "measurement_method": method,
        "platform": "Linux",
        "returncode": 0,
        "timed_out": False,
        "wall_time_s": 1.0,
        "peak_rss_bytes": 1024,
        "sample_interval_ms": 10.0,
        "argv": ["private-command"],
        "stdout_path": "/private/stdout",
    }


def _payloads(module):
    code = {
        "git_dirty": False,
        "git_revision": "a" * 40,
        "source_tree_sha256": "b" * 64,
    }
    diagnostics = _diagnostics(module)
    stages = [
        {"stage": name, "status": "completed"}
        for name in module.EXPECTED_STAGE_NAMES
    ]
    integrated = {
        "schema": module.INTEGRATED_SCHEMA,
        "status": "passed",
        "public_data_used": False,
        "fixture": {
            "hash": module.INTEGRATED_FIXTURE_HASH,
            "profile": "canonical-sidecar",
            "event_count": 414_721,
            "phase_count": 128,
            "point_count": 120,
        },
        "colmap": {
            "mode": "sidecar",
            "sidecar_executed": True,
            "fixture_only": False,
            "reference_evidence_eligible": True,
            "noncanonical_reasons": [],
            "sidecar_identity": _sidecar(),
        },
        "partial_resume": {"proved": True},
        "full_resume": {
            "proved": True,
            "record_hashes_equal": True,
            "output_hashes_equal": True,
            "checkpoint_hashes_equal": True,
        },
        "failure_proof": {"proved": True, "injected_stage": "frontend"},
        "stage_records": stages,
        "scene": {
            "status": "passed",
            "public_data_used": False,
            "fixture_hash": module.INTEGRATED_FIXTURE_HASH,
            "reference_evidence_eligible": True,
            "first_failure": None,
            "scene_diagnostics": diagnostics,
            "reprojection_report": {"after_primary": {"status": "available"}},
        },
        "code_identity": code,
    }
    hdbscan = {
        "fixture_hash": module.HDBSCAN_FIXTURE_HASH,
        "event_count": 168_960,
        "requested_cluster_count": 32,
        "result_cluster_count": 32,
        "noise_count": 0,
        "whole_sequence": True,
        "external_chunking": False,
        "external_subsampling": False,
        "external_approximation": False,
        "labels_sha256": "4" * 64,
    }
    injection = {
        "fixture_hash": module.COLMAP_FIXTURE_HASH,
        "view_count": 128,
        "track_count": 512,
        "all_pairs_image_pair_count": 8_128,
        "raw_correspondence_row_count": 4_161_536,
        "whole_sequence": True,
        "external_chunking": False,
        "external_subsampling": False,
        "external_approximation": False,
        "includes_geometric_verification": False,
        "includes_mapper": False,
    }
    importer = {
        **injection,
        "includes_geometric_verification": True,
        "verified_pair_count": 8_128,
        "verified_inlier_row_count": 4_161_536,
        "measurement": _measurement("linux_container_proc_process_tree_sampled"),
        "sidecar_identity": _sidecar(),
    }
    scale = {
        "schema": module.SCALE_SCHEMA,
        "status": "passed",
        "public_data_used": False,
        "reference_evidence_eligible": True,
        "code_identity": dict(code),
        "hdbscan": {
            "worker": hdbscan,
            "measurement": _measurement("linux_proc_process_tree_sampled"),
        },
        "colmap_injection": {
            "worker": injection,
            "measurement": _measurement("linux_proc_process_tree_sampled"),
        },
        "actual_matches_importer": importer,
        "hardware": {
            "platform": "Linux",
            "cpu_model": "test CPU",
            "physical_core_count": 8,
            "logical_cpu_count": 16,
            "mem_total_bytes": 32 * 1024**3,
            "source": "linux_proc_cpuinfo_meminfo",
        },
    }
    return integrated, scale


def test_summary_accepts_frozen_contract_and_removes_host_paths() -> None:
    module = _module()
    integrated, scale = _payloads(module)
    summary = module.build_summary(
        integrated, scale,
        integrated_sha256="5" * 64,
        scale_sha256="6" * 64,
    )
    assert summary["status"] == "candidate_passed_pending_independent_review"
    assert summary["integrated"]["full_resume_proved"] is True
    assert summary["scale"]["actual_matches_importer"][
        "verified_inlier_row_count"
    ] == 4_161_536
    assert not module._contains_host_path(summary)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda i, _s: i["code_identity"].update(git_dirty=True), "git_dirty"),
        (
            lambda i, _s: i["scene"]["scene_diagnostics"]["optimization"].update(
                final_nonpositive_depth_count=1,
            ),
            "non-positive-depth",
        ),
        (
            lambda _i, s: s["actual_matches_importer"].update(
                verified_pair_count=8_127,
            ),
            "verified_pair_count",
        ),
        (
            lambda i, _s: i["full_resume"].update(checkpoint_hashes_equal=False),
            "checkpoint_hashes_equal",
        ),
    ],
)
def test_summary_rejects_ineligible_or_drifted_evidence(mutation, message) -> None:
    module = _module()
    integrated, scale = _payloads(module)
    mutation(integrated, scale)
    with pytest.raises(ValueError, match=message):
        module.build_summary(
            copy.deepcopy(integrated), copy.deepcopy(scale),
            integrated_sha256="5" * 64, scale_sha256="6" * 64,
        )


def test_path_detector_rejects_absolute_strings_and_sensitive_keys() -> None:
    module = _module()
    assert module._contains_host_path({"nested": ["/home/private/data"]})
    assert module._contains_host_path({"argv": ["safe-looking"]})
    assert not module._contains_host_path({"hash": "a" * 64, "count": 3})


def test_sidecar_identity_normalizes_full_inspect_and_scale_aliases() -> None:
    module = _module()
    expected = _sidecar()
    inspected = {
        "image_id": expected["image_id"],
        "colmap_version": expected["colmap_version"],
        "colmap_tag_commit": expected["revision"],
        "colmap_binary_sha256": expected["colmap_binary_sha256"],
        "help_sha256": expected["help_sha256"],
        "labels": {
            "org.opencontainers.image.version": expected["version_label"],
            "org.opencontainers.image.revision": expected["revision"],
        },
    }
    assert module._sidecar_identity(inspected, "inspected") == expected
