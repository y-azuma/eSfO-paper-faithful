#!/usr/bin/env python3
"""Run the frozen eSfO TOPSPIN scopes; never retry an attempted scene."""

from __future__ import annotations

import argparse
from collections import Counter
import fcntl
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import time
from typing import Any

from esfo.provenance import atomic_write_json, canonical_hash, code_identity, file_identity, file_sha256
from esfo.stages import STAGE_CHECKPOINT_SCHEMA, STAGE_RECORD_SCHEMA
from esfo.topspin_input import TOPSPIN_ATTRIBUTION, TOPSPIN_REVIEW_SCENES, TOPSPIN_SCENES
from esfo.topspin_supervisor import run_topspin_scene_container


REPOSITORY = Path(__file__).resolve().parents[1]
GATE_D_AUTH = "artifacts/gate_d/gate_e_authorization.json"
GATE_E_FULL_AUTH = "artifacts/gate_e/full_authorization.json"
FIGURE7_AUTH = "artifacts/gate_e/figure7_authorization.json"
FIGURE7_DIAGNOSTIC = "artifacts/gate_e/diagnose_shared_track_support.py"
FIGURE7_RUN_NAME = "figure7-positive-v1"
SCOPE_SCENES = {
    "review": TOPSPIN_REVIEW_SCENES,
    "full": TOPSPIN_SCENES,
    "figure7": ("hubble-diagonal-fast",),
}
BATCH_SCHEMA = "esfo-topspin-batch-v1"
SUMMARY_SCHEMA = "esfo-topspin-batch-summary-v1"
_SHA256 = re.compile(r"[0-9a-f]{64}")
_COMMIT = re.compile(r"[0-9a-f]{40}")
_IMAGE = re.compile(r"sha256:[0-9a-f]{64}")
_WORKER_EXEC = "/opt/esfo-python/bin/python3.10"
_STAGES = (
    "input", "frontend", "colmap_execute", "colmap_validate", "frequency",
    "geometry", "optimization", "scene_report",
)
_UNAVAILABLE = (
    "frequency_error", "cad_icp_error_mm", "rotation_axis_error",
    "exact_plot_only_paper_statistics",
)
_STATUS = ("pending", "running", "failed", "completed")


def _object(value: Any, description: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{description} must be a JSON object")
    return value


def _read_object(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"expected a regular file: {path}")
    return _object(json.loads(path.read_text(encoding="utf-8")), str(path))


def _git(root: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ("git", *args), cwd=root, check=check, timeout=30,
        stdin=subprocess.DEVNULL, capture_output=True, text=True,
    )


def _ancestor(root: Path, revision: str, head: str) -> bool:
    return _git(root, "merge-base", "--is-ancestor", revision, head, check=False).returncode == 0


def _clean_identity(root: Path) -> dict[str, Any]:
    identity = code_identity(root)
    if (
        identity.get("git_dirty") is not False
        or _git(root, "status", "--porcelain=v1", "--untracked-files=all").stdout
        or not _COMMIT.fullmatch(identity.get("git_revision") or "")
        or not _SHA256.fullmatch(identity.get("source_tree_sha256") or "")
    ):
        raise ValueError("TOPSPIN requires a clean, committed Git checkout")
    return identity


def _read_committed_auth(root: Path, name: str, schema: str, head: str) -> dict[str, Any]:
    result = _git(root, "show", f"{head}:{name}", check=False)
    if result.returncode != 0:
        raise ValueError(f"TOPSPIN execution is blocked: committed approval missing ({name})")
    value = _object(json.loads(result.stdout), name)
    review_head = value.get("review_head", "")
    if (
        value.get("schema") != schema
        or value.get("codex_approved") is not True
        or value.get("claude_code_approved") is not True
        or not isinstance(review_head, str) or not _COMMIT.fullmatch(review_head)
        or review_head == head or not _ancestor(root, review_head, head)
    ):
        raise ValueError(f"TOPSPIN execution is blocked: invalid approval ({name})")
    return {"review_head": review_head, "content": value}


def _check_authorizations(
    root: Path, scope: str, identity: dict[str, Any], review_summary: Path | None,
    run_root: Path | None = None,
) -> dict[str, Any]:
    head = identity["git_revision"]
    if scope == "figure7":
        if review_summary is not None:
            raise ValueError("figure7 scope does not take a prior review summary")
        approval = _read_committed_auth(
            root, FIGURE7_AUTH, "esfo-topspin-figure7-authorization-v1", head,
        )
        content = approval["content"]
        if (
            run_root is None or run_root.name != FIGURE7_RUN_NAME
            or content.get("scope") != "figure7"
            or content.get("scene_order") != list(SCOPE_SCENES["figure7"])
            or content.get("run_root_basename") != FIGURE7_RUN_NAME
            or content.get("run_root_sha256") != canonical_hash(str(run_root.resolve()))
            or content.get("source_tree_sha256") != identity["source_tree_sha256"]
            or not isinstance(content.get("input_audit_sha256"), str)
            or not _SHA256.fullmatch(content["input_audit_sha256"])
        ):
            raise ValueError("figure7 authorization does not bind this fixed single-scene run")
        authorizations = {"figure7": approval}
        reviewed = approval["review_head"]
    else:
        authorizations = {"gate_d": _read_committed_auth(
            root, GATE_D_AUTH, "esfo-gate-e-authorization-v1", head,
        )}
        reviewed = authorizations["gate_d"]["review_head"]
    if _git(
        root, "diff", "--quiet", "--no-ext-diff", "--no-textconv", reviewed, head, "--",
        "esfo", "tests", "containers", "scripts", "pyproject.toml", "setup.py", ".github",
        *((FIGURE7_DIAGNOSTIC,) if scope == "figure7" else ()),
        check=False,
    ).returncode != 0:
        raise ValueError("TOPSPIN execution is blocked: executable files differ from the reviewed revision")
    if scope == "figure7":
        return authorizations
    if scope == "review":
        if review_summary is not None:
            raise ValueError("review scope does not take a prior review summary")
        return authorizations
    if scope != "full" or review_summary is None:
        raise ValueError("full scope requires a terminal, independently reviewed 3-scene summary")
    approval = _read_committed_auth(
        root, GATE_E_FULL_AUTH, "esfo-topspin-full-authorization-v1", head,
    )
    expected = approval["content"].get("review_summary_sha256")
    if not isinstance(expected, str) or not _SHA256.fullmatch(expected):
        raise ValueError("full authorization lacks a review summary SHA-256")
    actual = file_sha256(review_summary)
    if actual != expected:
        raise ValueError("3-scene review summary SHA-256 disagrees with committed approval")
    value = _read_object(review_summary)
    review_code = _object(value.get("code_identity"), "review summary code identity")
    if (
        value.get("schema") != SUMMARY_SCHEMA or value.get("scope") != "review"
        or value.get("scene_order") != list(TOPSPIN_REVIEW_SCENES)
        or value.get("scene_denominator") != len(TOPSPIN_REVIEW_SCENES)
        or value.get("terminal") is not True
        or review_code.get("git_dirty") is not False
        or review_code.get("git_revision") != approval["review_head"]
        or review_code.get("source_tree_sha256") != identity["source_tree_sha256"]
    ):
        raise ValueError("review summary is not a terminal frozen-scope run of this method")
    statuses = _object(value.get("scenes"), "review summary scenes")
    if set(statuses) != set(TOPSPIN_REVIEW_SCENES) or any(
        _object(row, "review summary scene").get("status") not in {"completed", "failed"}
        or row.get("blocks_next_scene") is not False for row in statuses.values()
    ):
        raise ValueError("review summary does not contain exactly three verified terminal attempts")
    authorizations["full"] = approval
    authorizations["review_summary_sha256"] = actual
    return authorizations


def _verify_image(image_id: str, identity: dict[str, Any]) -> None:
    if not _IMAGE.fullmatch(image_id):
        raise ValueError("TOPSPIN worker image must be an immutable sha256 ID")
    result = subprocess.run(
        ("docker", "--host", "unix:///var/run/docker.sock", "image", "inspect", image_id),
        check=True, timeout=30, stdin=subprocess.DEVNULL, capture_output=True, text=True,
    )
    data = json.loads(result.stdout)
    if not isinstance(data, list) or len(data) != 1:
        raise ValueError("Docker image inspect must return one immutable record")
    image = _object(data[0], "Docker image inspect record")
    config = _object(image.get("Config"), "Docker image config")
    labels = _object(config.get("Labels"), "Docker image labels")
    if (
        image.get("Id") != image_id or image.get("Os") != "linux"
        or labels.get("org.esfo.git.revision") != identity["git_revision"]
        or labels.get("org.esfo.source.sha256") != identity["source_tree_sha256"]
    ):
        raise ValueError("Docker image is not bound to the clean run revision and source tree")


def _stage_progress(worker: Path) -> dict[str, Any]:
    active_path = worker / "active_stage.json"
    try:
        active = _read_object(active_path).get("stage")
        if not isinstance(active, str):
            active = None
    except (OSError, ValueError):
        active = None
    checkpoints = []
    # Retain exactly the files which can be independently audited; this is
    # progress evidence, not authorization to resume a killed stage.
    for index, stage in enumerate(_STAGES, start=1):
        path = _checkpoint_path(worker, index, stage)
        if path.is_file() and not path.is_symlink():
            checkpoints.append({"stage": stage, "artifact": file_identity(path)})
    return {"active_stage": active, "stage_checkpoints": checkpoints}


def _checkpoint_path(worker: Path, stage_number: int, name: str) -> Path:
    return worker / "stages" / f"{stage_number:02d}_{name}.stage.json"


def _inspect_worker_report(
    worker: Path, scene: str, identity: dict[str, Any], image_id: str,
) -> dict[str, Any]:
    path = worker / "scene_result.json"
    result = _read_object(path)
    status = result.get("status")
    if (
        result.get("schema") != "esfo-topspin-scene-v1" or result.get("scene") != scene
        or status not in {"completed", "failed"}
    ):
        raise ValueError("scene outcome has invalid schema, name, or status")
    stages = result.get("stages")
    if not isinstance(stages, list) or len(stages) > len(_STAGES):
        raise ValueError("scene outcome has an invalid stage list")
    prior_checkpoint = None
    for stage_index, stage in enumerate(stages):
        stage = _object(stage, "worker stage")
        stage_name = _STAGES[stage_index]
        expected_status = "failed" if status == "failed" and stage_index == len(stages) - 1 else "completed"
        if stage.get("stage") != stage_name or stage.get("status") != expected_status:
            raise ValueError("scene outcome stages disagree with the frozen sequence")
        code = _object(stage.get("code_identity"), "stage code identity")
        deps = _object(stage.get("dependencies"), "stage dependency identity")
        if (
            code.get("git_revision") != identity["git_revision"]
            or code.get("source_tree_sha256") != identity["source_tree_sha256"]
            or deps.get("image_id") != image_id
        ):
            raise ValueError("scene stage identity disagrees with batch identity")
        checkpoint_path = _checkpoint_path(worker, stage_index + 1, stage_name)
        checkpoint = _read_object(checkpoint_path)
        fingerprint = stage.get("fingerprint")
        if (
            stage.get("schema") != STAGE_RECORD_SCHEMA
            or not isinstance(fingerprint, str) or not _SHA256.fullmatch(fingerprint)
            or stage.get("upstream_record_sha256") != prior_checkpoint
            or checkpoint.get("schema") != STAGE_CHECKPOINT_SCHEMA
            or checkpoint.get("fingerprint") != fingerprint
            or checkpoint.get("record") != stage
            or checkpoint.get("record_sha256") != canonical_hash(stage)
        ):
            raise ValueError("scene report disagrees with its on-disk checkpoint chain")
        prior_checkpoint = file_sha256(checkpoint_path)

    failure = result.get("first_failure")
    score = None
    if status == "completed":
        if failure is not None or len(stages) != len(_STAGES):
            raise ValueError("successful scene outcome is incomplete or contains a failure")
        diagnostics = _object(result.get("diagnostics"), "scene diagnostics")
        optimization = _object(diagnostics.get("optimization"), "optimization diagnostic")
        score = _object(optimization.get("value"), "optimization diagnostic value").get(
            "signed_frequency_hz",
        )
        if optimization.get("status") != "available" or isinstance(score, bool) or (
            not isinstance(score, (float, int)) or not math.isfinite(score)
        ):
            raise ValueError("successful scene lacks a finite signed frequency")
    else:
        failure = _object(failure, "scene first failure")
        if not isinstance(failure.get("code"), str) or not isinstance(failure.get("stage"), str):
            raise ValueError("failed scene outcome lacks its first failure code or stage")
        if not stages and failure["stage"] != "input":
            raise ValueError("only input validation may fail before the first checkpoint")
    return {"status": status, "first_failure": failure, "signed_frequency_hz": score,
            "worker_report": file_identity(path)}


def _finalize_scene(scene: str, root: Path, plan: dict[str, Any]) -> dict[str, Any]:
    result_path = root / "container_result.json"
    worker = root / "worker"
    result = _read_object(result_path)
    if (
        result.get("schema") != "esfo-topspin-container-attempt-v1"
        or result.get("scene") != scene or result.get("image_id") != plan["image_id"]
        or result.get("status") not in {"failed", "completed"}
    ):
        raise ValueError("supervisor outcome does not bind the expected scene and image")
    progress = _stage_progress(worker)
    data = {
        "container_report": file_identity(result_path), **progress,
        "elapsed_s": result.get("elapsed_s"),
        "cgroup_memory_peak_bytes": result.get("cgroup_memory_peak_bytes"),
        # An unconfirmed container can be orphaned. Keep its attempt in the
        # denominator, and do not start another scene while this is unresolved.
        "blocks_next_scene": result.get("container_removed") is not True,
    }
    outcome = result.get("outcome")
    trusted_worker = result["status"] == "completed" and outcome == "worker_exited_zero"
    if trusted_worker:
        try:
            return {**data, **_inspect_worker_report(worker, scene, plan["code_identity"], plan["image_id"])}
        except (OSError, ValueError) as error:
            outcome = "worker_outcome_unverified"
            detail = str(error)
    else:
        outcome = str(outcome or "supervisor_failure")
        detail = result.get("control_error") or result.get("cleanup_error")
    return {
        **data, "status": "failed", "signed_frequency_hz": None,
        "first_failure": {"code": outcome, "stage": progress["active_stage"] or "execution", "detail": detail},
    }


def summarize_ledger(ledger: dict[str, Any]) -> dict[str, Any]:
    if ledger.get("schema") != BATCH_SCHEMA or ledger.get("scope") not in SCOPE_SCENES:
        raise ValueError("invalid TOPSPIN batch ledger")
    order = SCOPE_SCENES[ledger["scope"]]
    scenes = _object(ledger.get("scenes"), "ledger scenes")
    if ledger.get("scene_order") != list(order) or set(scenes) != set(order):
        raise ValueError("ledger scene set differs from the frozen denominator")
    counts = Counter()
    failures = Counter()
    rates = {speed: [] for speed in ("slow", "med", "fast")}
    for scene in order:
        data = _object(scenes[scene], "ledger scene")
        status = data.get("status")
        if status not in _STATUS:
            raise ValueError(f"unrecognized ledger status for {scene}")
        counts[status] += 1
        if status == "failed":
            failure = _object(data.get("first_failure"), "ledger failure")
            failures[failure["code"]] += 1
        if status == "completed":
            score = data.get("signed_frequency_hz")
            if not isinstance(score, (int, float)) or isinstance(score, bool) or not math.isfinite(score):
                raise ValueError(f"invalid successful-scene frequency for {scene}")
            rates[scene.rsplit("-", 1)[1]].append(abs(score))
    return {
        "schema": SUMMARY_SCHEMA, "scope": ledger["scope"], "scene_order": list(order),
        "scene_denominator": len(order), "terminal": not (counts["pending"] or counts["running"]),
        "status_counts": {status: counts[status] for status in _STATUS},
        "failure_counts": dict(failures), "image_id": ledger["image_id"],
        "code_identity": ledger["code_identity"], "scenes": scenes,
        "dataset_attribution": dict(TOPSPIN_ATTRIBUTION),
        "frequency_consistency": {
            "interpretation": "magnitude among successful scenes; categorical consistency, not accuracy",
            "by_speed_label": {
                speed: {
                    "successful_scene_count": len(values),
                    "scene_denominator": sum(scene.endswith(f"-{speed}") for scene in order),
                    "median_hz": statistics.median(values) if values else None,
                    "min_hz": min(values) if values else None,
                    "max_hz": max(values) if values else None,
                } for speed, values in rates.items()
            },
        },
        "unavailable_metrics": {
            name: {"status": "unavailable", "reason": "no_authenticated_reference", "value": None}
            for name in _UNAVAILABLE
        },
    }


def _persist(root: Path, ledger: dict[str, Any]) -> None:
    summary = summarize_ledger(ledger)
    atomic_write_json(root / "ledger.json", ledger)
    atomic_write_json(root / "summary.json", summary)


def run_batch(
    *, scope: str, raw_root: Path, archive_root: Path, run_root: Path, image_id: str,
    review_summary: Path | None = None, repository: Path = REPOSITORY,
) -> dict[str, Any]:
    if scope not in SCOPE_SCENES:
        raise ValueError("unrecognized TOPSPIN scope")
    identity = _clean_identity(repository)
    authorizations = _check_authorizations(repository, scope, identity, review_summary, run_root)
    _verify_image(image_id, identity)
    order = SCOPE_SCENES[scope]
    raw_root, archive_root = (path.resolve(strict=True) for path in (raw_root, archive_root))
    run_root = run_root.resolve()
    if (not raw_root.is_dir() or not archive_root.is_dir() or any(
        run_root.is_relative_to(path) or path.is_relative_to(run_root)
        for path in (raw_root, archive_root)
    )):
        raise ValueError("run root and input roots must be separate directories")
    input_audit = file_identity(raw_root / "acquisition_audit.json")
    if (
        scope == "figure7"
        and input_audit["sha256"] != authorizations["figure7"]["content"]["input_audit_sha256"]
    ):
        raise ValueError("figure7 acquisition audit differs from committed approval")
    plan = {
        "schema": BATCH_SCHEMA, "scope": scope, "scene_order": list(order),
        "code_identity": identity, "image_id": image_id, "authorizations": authorizations,
        "launcher_sha256": file_sha256(Path(__file__)),
        "input_audit": input_audit,
        "raw_root": str(raw_root), "archive_root": str(archive_root),
        "dataset_attribution": {**TOPSPIN_ATTRIBUTION, "creators": list(TOPSPIN_ATTRIBUTION["creators"])},
    }
    if scope == "figure7":
        # Reserve exactly one output slot atomically. A prior aborted or
        # terminal invocation is evidence to inspect, never work to restart.
        run_root.mkdir(mode=0o700)
    else:
        run_root.mkdir(parents=True, exist_ok=True, mode=0o700)
    lock_path = run_root / ".batch.lock"
    if lock_path.is_symlink():
        raise ValueError("batch lock must not be symlinked")
    with lock_path.open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("this TOPSPIN batch already has a live launcher") from error
        ledger_path = run_root / "ledger.json"
        if ledger_path.is_file():
            ledger = _read_object(ledger_path)
            if {key: ledger.get(key) for key in plan} != plan:
                raise ValueError("existing batch identity does not match; no scene was relaunched")
            summarize_ledger(ledger)
        else:
            if any(path != lock_path for path in run_root.iterdir()):
                raise ValueError("existing run root is not an empty or verifiable TOPSPIN batch")
            ledger = {**plan, "scenes": {scene: {"status": "pending"} for scene in order}}
            _persist(run_root, ledger)

        scenes = ledger["scenes"]
        for scene in order:
            entry = scenes[scene]
            directory = run_root / "scenes" / scene
            if entry.get("blocks_next_scene") is True:
                raise RuntimeError(f"prior container cleanup unconfirmed for {scene}; batch stopped")
            if entry["status"] in {"failed", "completed"}:
                continue
            if entry["status"] == "running":
                if not (directory / "container_result.json").is_file():
                    raise RuntimeError(f"{scene} may still be active or orphaned; never restart automatically")
            else:
                if directory.exists() or directory.is_symlink():
                    raise RuntimeError(f"unrecorded prior scene path for {scene}; never overwrite")
                scenes[scene] = {"status": "running", "started_unix_ns": time.time_ns()}
                _persist(run_root, ledger)
                run_topspin_scene_container(
                    scene_name=scene, image_id=image_id, raw_root=raw_root,
                    archive_root=archive_root, output_root=directory,
                    argv=(_WORKER_EXEC, "-m", "esfo.topspin_worker", "--scene", scene,
                          "--image-id", image_id),
                )
            scenes[scene] = _finalize_scene(scene, directory, plan)
            _persist(run_root, ledger)
            if scenes[scene]["blocks_next_scene"]:
                raise RuntimeError(f"container cleanup unconfirmed for {scene}; other scenes were not launched")
        return summarize_ledger(ledger)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="action", required=True)
    run = subcommands.add_parser("run", help="launch the next never-attempted scene in the specified batch")
    report = subcommands.add_parser("report", help="inspect the durable batch ledger without launching work")
    run.add_argument("--scope", choices=tuple(SCOPE_SCENES), required=True)
    run.add_argument("--raw-root", type=Path, required=True)
    run.add_argument("--archive-root", type=Path, required=True)
    run.add_argument("--image-id", required=True)
    run.add_argument("--review-summary", type=Path)
    for child in (run, report):
        child.add_argument("--run-root", type=Path, required=True)
    arguments = vars(parser.parse_args())
    action = arguments.pop("action")
    try:
        if action == "run":
            result = run_batch(**arguments)
        else:
            result = summarize_ledger(_read_object(arguments["run_root"] / "ledger.json"))
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        parser.exit(2, f"eSfO TOPSPIN: {error}\n")
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
