from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess

import pytest


_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_topspin.py"
_SPEC = importlib.util.spec_from_file_location("esfo_test_topspin_batch", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
batch = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(batch)

CODE = {
    "git_revision": "a" * 40, "git_dirty": False, "source_tree_sha256": "b" * 64,
}
IMAGE = "sha256:" + "c" * 64
REVIEW_HEAD = "d" * 40


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture
def params(tmp_path, monkeypatch):
    monkeypatch.setattr(batch, "_clean_identity", lambda _: CODE.copy())
    monkeypatch.setattr(batch, "_check_authorizations", lambda *_: {"gate_d": "test-review"})
    monkeypatch.setattr(batch, "_verify_image", lambda *_: None)
    raw, archives = tmp_path / "raw", tmp_path / "archives"
    raw.mkdir()
    archives.mkdir()
    _write(raw / "acquisition_audit.json", {})
    return dict(scope="review", raw_root=raw, archive_root=archives,
                run_root=tmp_path / "runs", image_id=IMAGE)


def _worker(scene, *, status="completed"):
    success = status == "completed"
    return {
        "schema": "esfo-topspin-scene-v1", "scene": scene, "status": status,
        "first_failure": None if success else {"code": "input_validation_failure", "stage": "input"},
        "stages": [
            {"stage": stage, "status": "completed", "code_identity": CODE,
             "dependencies": {"image_id": IMAGE}} for stage in batch._STAGES
        ] if success else [],
        "diagnostics": {"optimization": {"status": "available", "value": {
            "signed_frequency_hz": -0.27,
        }}} if success else {},
    }


def _write_worker(directory, result):
    prior = None
    for index, stage in enumerate(result["stages"], 1):
        stage.update(schema=batch.STAGE_RECORD_SCHEMA, fingerprint="d" * 64,
                     upstream_record_sha256=prior)
        path = batch._checkpoint_path(directory, index, stage["stage"])
        _write(path, {
            "schema": batch.STAGE_CHECKPOINT_SCHEMA, "fingerprint": stage["fingerprint"],
            "record": stage, "record_sha256": batch.canonical_hash(stage),
        })
        prior = batch.file_sha256(path)
    _write(directory / "scene_result.json", result)


def _container(directory, scene, *, outcome="worker_exited_zero", removed=True):
    result = {
        "schema": "esfo-topspin-container-attempt-v1", "scene": scene, "image_id": IMAGE,
        "status": "completed" if outcome == "worker_exited_zero" else "failed",
        "outcome": outcome, "container_removed": removed, "elapsed_s": 10.0,
        "cgroup_memory_peak_bytes": 4096,
    }
    _write(directory / "container_result.json", result)
    return result


def test_review_counts_all_scenes_and_does_not_retry(params, monkeypatch):
    calls = []
    def run(*, scene_name, output_root, argv, **_):
        calls.append(scene_name)
        assert argv == ("/opt/esfo-python/bin/python3.10", "-m", "esfo.topspin_worker",
                        "--scene", scene_name, "--image-id", IMAGE)
        worker = output_root / "worker"
        if len(calls) == 2:
            _write(worker / "active_stage.json", {"stage": "frontend"})
            _write(worker / "stages" / "01_input.stage.json", {"record": "partial evidence"})
            return _container(output_root, scene_name, outcome="resource_oom")
        _write_worker(worker, _worker(
            scene_name, status="completed" if len(calls) == 1 else "failed",
        ))
        return _container(output_root, scene_name)

    monkeypatch.setattr(batch, "run_topspin_scene_container", run)
    summary = batch.run_batch(**params)
    assert calls == list(batch.TOPSPIN_REVIEW_SCENES)
    assert summary["scene_denominator"] == 3 and summary["terminal"]
    assert summary["status_counts"] == {"completed": 1, "failed": 2, "pending": 0, "running": 0}
    assert summary["failure_counts"] == {"resource_oom": 1, "input_validation_failure": 1}
    failed = summary["scenes"][calls[1]]
    assert failed["first_failure"]["stage"] == "frontend"
    assert failed["stage_checkpoints"][0]["stage"] == "input"
    assert failed["cgroup_memory_peak_bytes"] == 4096
    assert summary["unavailable_metrics"]["frequency_error"]["value"] is None
    groups = summary["frequency_consistency"]["by_speed_label"]
    assert groups["slow"]["median_hz"] == 0.27 and groups["med"]["median_hz"] is None
    assert batch.run_batch(**params) == summary
    assert calls == list(batch.TOPSPIN_REVIEW_SCENES)


def test_unconfirmed_active_scene_is_never_relaunched(params, monkeypatch):
    calls = []
    def run(*, scene_name, **_):
        calls.append(scene_name)
        raise KeyboardInterrupt

    monkeypatch.setattr(batch, "run_topspin_scene_container", run)
    with pytest.raises(KeyboardInterrupt):
        batch.run_batch(**params)
    with pytest.raises(RuntimeError, match="active or orphaned"):
        batch.run_batch(**params)
    result = batch._read_object(params["run_root"] / "summary.json")
    assert result["status_counts"]["pending"] == 2 and result["status_counts"]["running"] == 1
    assert not result["terminal"]
    assert len(calls) == 1


def test_can_adopt_durable_result_after_launcher_crash(params, monkeypatch):
    first = batch.TOPSPIN_REVIEW_SCENES[0]
    calls = []
    def run(*, scene_name, output_root, **_):
        calls.append(scene_name)
        result = _container(output_root, scene_name, outcome="resource_timeout")
        if scene_name == first:
            raise KeyboardInterrupt
        return result

    monkeypatch.setattr(batch, "run_topspin_scene_container", run)
    with pytest.raises(KeyboardInterrupt):
        batch.run_batch(**params)
    assert batch.run_batch(**params)["failure_counts"] == {"resource_timeout": 3}
    assert calls == list(batch.TOPSPIN_REVIEW_SCENES)


def test_unremoved_container_blocks_next_scene(params, monkeypatch):
    calls = []
    def run(*, scene_name, output_root, **_):
        calls.append(scene_name)
        return _container(output_root, scene_name, outcome="worker_state_unconfirmed", removed=False)

    monkeypatch.setattr(batch, "run_topspin_scene_container", run)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="cleanup unconfirmed"):
            batch.run_batch(**params)
    summary = batch._read_object(params["run_root"] / "summary.json")
    assert summary["status_counts"]["failed"] == 1
    assert summary["status_counts"]["pending"] == 2
    assert len(calls) == 1


def test_worker_success_cannot_be_claimed_for_mismatched_record(tmp_path):
    scene = batch.TOPSPIN_REVIEW_SCENES[0]
    _container(tmp_path, scene)
    worker = _worker(scene)
    worker["stages"][0]["dependencies"]["image_id"] = "sha256:" + "e" * 64
    _write_worker(tmp_path / "worker", worker)
    outcome = batch._finalize_scene(scene, tmp_path, {"image_id": IMAGE, "code_identity": CODE})
    assert outcome["status"] == "failed"
    assert outcome["first_failure"]["code"] == "worker_outcome_unverified"


def test_worker_report_cannot_diverge_from_its_checkpoint_chain(tmp_path):
    scene = batch.TOPSPIN_REVIEW_SCENES[0]
    _container(tmp_path, scene)
    worker = tmp_path / "worker"
    _write_worker(worker, _worker(scene))
    checkpoint = batch._checkpoint_path(worker, 1, "input")
    payload = batch._read_object(checkpoint)
    payload["record_sha256"] = "0" * 64
    _write(checkpoint, payload)
    outcome = batch._finalize_scene(scene, tmp_path, {"image_id": IMAGE, "code_identity": CODE})
    assert outcome["status"] == "failed"
    assert "checkpoint chain" in outcome["first_failure"]["detail"]


def test_committed_gate_d_approval_requires_both_reviewers(tmp_path, monkeypatch):
    def rejected(*_args, **_kwargs):
        return subprocess.CompletedProcess((), 128, "", "not committed")
    monkeypatch.setattr(batch, "_git", rejected)
    with pytest.raises(ValueError, match="committed approval missing"):
        batch._check_authorizations(tmp_path, "review", CODE, None)
    with pytest.raises(ValueError, match="figure7_authorization"):
        batch._check_authorizations(tmp_path, "figure7", CODE, None, tmp_path / batch.FIGURE7_RUN_NAME)

    value = {"schema": "esfo-gate-e-authorization-v1", "review_head": REVIEW_HEAD,
             "codex_approved": True, "claude_code_approved": False}
    monkeypatch.setattr(batch, "_git", lambda *_a, **_k: subprocess.CompletedProcess(
        (), 0, json.dumps(value), "",
    ))
    with pytest.raises(ValueError, match="invalid approval"):
        batch._check_authorizations(tmp_path, "review", CODE, None)
    value["schema"] = "esfo-topspin-figure7-authorization-v1"
    with pytest.raises(ValueError, match="invalid approval"):
        batch._check_authorizations(tmp_path, "figure7", CODE, None, tmp_path / batch.FIGURE7_RUN_NAME)
    value["schema"] = "esfo-gate-e-authorization-v1"
    value["claude_code_approved"] = True
    assert batch._check_authorizations(tmp_path, "review", CODE, None)["gate_d"]["review_head"] == REVIEW_HEAD


def test_full_gate_binds_complete_review_scope_and_unchanged_source(tmp_path, monkeypatch):
    path = tmp_path / "summary.json"
    summary = {
        "schema": batch.SUMMARY_SCHEMA, "scope": "review",
        "scene_order": list(batch.TOPSPIN_REVIEW_SCENES), "scene_denominator": 3, "terminal": True,
        "code_identity": {**CODE, "git_revision": REVIEW_HEAD},
        "scenes": {scene: {"status": "failed", "blocks_next_scene": False}
                   for scene in batch.TOPSPIN_REVIEW_SCENES},
    }
    _write(path, summary)
    sha = batch.file_sha256(path)
    approved = lambda *_: {"review_head": REVIEW_HEAD, "content": {"review_summary_sha256": sha}}
    monkeypatch.setattr(batch, "_read_committed_auth", approved)
    monkeypatch.setattr(batch, "_git", lambda *_a, **_k: subprocess.CompletedProcess((), 0, "", ""))
    with pytest.raises(ValueError, match="reviewed 3-scene summary"):
        batch._check_authorizations(tmp_path, "full", CODE, None)
    assert batch._check_authorizations(tmp_path, "full", CODE, path)["review_summary_sha256"] == sha
    summary["scene_denominator"] = 2
    _write(path, summary)
    with pytest.raises(ValueError, match="SHA-256"):
        batch._check_authorizations(tmp_path, "full", CODE, path)
    sha = batch.file_sha256(path)
    with pytest.raises(ValueError, match="terminal frozen-scope"):
        batch._check_authorizations(tmp_path, "full", CODE, path)
    summary.update(scope="figure7", scene_denominator=1, scene_order=["hubble-diagonal-fast"],
                   scenes={"hubble-diagonal-fast": {"status": "completed", "blocks_next_scene": False}})
    _write(path, summary)
    sha = batch.file_sha256(path)
    with pytest.raises(ValueError, match="terminal frozen-scope"):
        batch._check_authorizations(tmp_path, "full", CODE, path)


def test_gate_approval_does_not_carry_over_to_executable_changes(tmp_path, monkeypatch):
    approved = {"review_head": REVIEW_HEAD, "content": {}}
    monkeypatch.setattr(batch, "_read_committed_auth", lambda *_: approved)
    def changed(root, *args, **kwargs):
        assert root == tmp_path
        assert args[:7] == ("diff", "--quiet", "--no-ext-diff", "--no-textconv",
                           REVIEW_HEAD, CODE["git_revision"], "--")
        assert {"esfo", "containers", "scripts", "setup.py"}.issubset(args[7:])
        return subprocess.CompletedProcess(args, 1, "", "")
    monkeypatch.setattr(batch, "_git", changed)
    with pytest.raises(ValueError, match="executable files differ"):
        batch._check_authorizations(tmp_path, "review", CODE, None)


def test_figure7_authorization_is_separate_and_binds_one_root(tmp_path, monkeypatch):
    run_root = tmp_path / batch.FIGURE7_RUN_NAME
    content = {
        "scope": "figure7", "scene_order": ["hubble-diagonal-fast"],
        "run_root_basename": batch.FIGURE7_RUN_NAME,
        "source_tree_sha256": CODE["source_tree_sha256"], "input_audit_sha256": "0" * 64,
        "run_root_sha256": batch.canonical_hash(str(run_root.resolve())),
    }
    reads = []

    def read(_root, path, schema, _head):
        reads.append((path, schema))
        return {"review_head": REVIEW_HEAD, "content": content}

    monkeypatch.setattr(batch, "_read_committed_auth", read)
    monkeypatch.setattr(batch, "_git", lambda *_, **__: subprocess.CompletedProcess((), 0, "", ""))
    approvals = batch._check_authorizations(tmp_path, "figure7", CODE, None, run_root)
    assert set(approvals) == {"figure7"}
    assert reads == [(batch.FIGURE7_AUTH, "esfo-topspin-figure7-authorization-v1")]
    with pytest.raises(ValueError, match="does not take"):
        batch._check_authorizations(tmp_path, "figure7", CODE, run_root, run_root)
    with pytest.raises(ValueError, match="does not bind"):
        batch._check_authorizations(tmp_path, "figure7", CODE, None, tmp_path / "other" / run_root.name)
    content["scene_order"] += ["camera-diagonal-slow"]
    with pytest.raises(ValueError, match="does not bind"):
        batch._check_authorizations(tmp_path, "figure7", CODE, None, run_root)


def test_figure7_runs_only_named_scene_once_with_fixed_input(params, monkeypatch):
    audit = params["raw_root"] / "acquisition_audit.json"
    content = {"input_audit_sha256": batch.file_sha256(audit)}
    params.update(scope="figure7", run_root=params["run_root"].parent / batch.FIGURE7_RUN_NAME)
    monkeypatch.setattr(batch, "_check_authorizations", lambda *_: {"figure7": {"content": content}})
    calls = []

    def run(*, scene_name, output_root, **_):
        calls.append(scene_name)
        return _container(output_root, scene_name, outcome="resource_timeout")

    monkeypatch.setattr(batch, "run_topspin_scene_container", run)
    _write(audit, {"changed": True})
    with pytest.raises(ValueError, match="acquisition audit differs"):
        batch.run_batch(**params)
    assert not calls and not params["run_root"].exists()
    _write(audit, {})
    summary = batch.run_batch(**params)
    assert summary["scope"] == "figure7" and summary["scene_denominator"] == 1
    assert summary["terminal"] and summary["status_counts"]["failed"] == 1
    with pytest.raises(FileExistsError):
        batch.run_batch(**params)
    assert calls == ["hubble-diagonal-fast"]
