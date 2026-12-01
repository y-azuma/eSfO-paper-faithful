from __future__ import annotations

import json
from pathlib import Path
import subprocess

import pytest

from esfo import topspin_supervisor as guard


IMAGE = "sha256:" + "a" * 64
CID = "b" * 64


class LocalDocker:
    def __init__(self, *, exit_code=0, oom=False, timeout=False,
                 watchdog=False, invalid_limit=False, oom_in_trailer=False):
        self.exit_code = exit_code
        self.oom = oom
        self.timeout = timeout
        self.watchdog = watchdog
        self.invalid_limit = invalid_limit
        self.oom_in_trailer = oom_in_trailer
        self.commands = []
        self.create = None
        self.status = "created"

    def __call__(self, *args, timeout=30, check=True):
        self.commands.append(args)
        action = args[0]
        stdout = ""
        if action == "info":
            stdout = "linux 2\n"
        elif action == "create":
            self.create = args
            stdout = CID + "\n"
        elif action == "container":
            assert args[1:] == ("inspect", CID)
            create = self.create
            assert create is not None
            label, _, attempt = create[create.index("--label") + 1].partition("=")
            stdout = json.dumps([{
                "Id": CID, "Image": IMAGE,
                "Name": "/" + create[create.index("--name") + 1],
                "Config": {"Labels": {label: attempt}},
                "HostConfig": {
                    "Memory": 0 if self.invalid_limit else guard.TOPSPIN_MEMORY_BYTES,
                    "MemorySwap": guard.TOPSPIN_MEMORY_BYTES,
                    "CgroupnsMode": "private", "NetworkMode": "none",
                    "Privileged": False, "ReadonlyRootfs": True,
                    "RestartPolicy": {"Name": "no"},
                },
                "State": {
                    "Status": self.status, "Running": self.status == "running",
                    "ExitCode": self.exit_code, "OOMKilled": self.oom,
                    "Error": "", "StartedAt": "1970-01-01T00:00:00.00Z",
                    "FinishedAt": "1970-01-01T00:00:01.00Z",
                },
            }])
        elif action == "start":
            assert args[1:] == (CID,)
            self.status = "running"
        elif action == "wait":
            assert args[1:] == (CID,)
            assert 0 < timeout <= guard.TOPSPIN_WALL_SECONDS
            if self.timeout:
                raise subprocess.TimeoutExpired(args, timeout)
            if self.watchdog or self.oom_in_trailer:
                create = self.create
                assert create is not None
                label = create[create.index("--label") + 1]
                output = next(arg for arg in create if arg.endswith("target=/output"))
                path = Path(output.removeprefix("type=bind,source=").removesuffix(
                    ",target=/output",
                ))
                attempt = label.split("=")[1]
                if self.watchdog:
                    (path / guard._DEADLINE_MARKER).write_text(attempt + "\n")
                if self.oom_in_trailer:
                    (path / guard._MEMORY_TRAILER).write_text(
                        f"attempt {attempt}\nmemory_peak_bytes 27917287424\noom_kill 1\n"
                    )
            self.status = "exited"
            stdout = str(self.exit_code) + "\n"
        elif action == "kill":
            assert args[1:] == ("--signal=KILL", CID)
            self.exit_code = 137
            self.status = "exited"
        elif action == "rm":
            assert args[1:] == (CID,)
            assert self.status in {"exited", "created"}
        else:
            raise AssertionError(f"unexpected Docker command: {args}")
        return subprocess.CompletedProcess(args, 0, stdout, "")


@pytest.fixture
def paths(tmp_path, monkeypatch):
    monkeypatch.setattr(guard.platform, "system", lambda: "Linux")
    raw = tmp_path / "raw"
    archives = tmp_path / "archives"
    raw.mkdir()
    archives.mkdir()
    return {
        "scene_name": "camera-diagonal-slow", "image_id": IMAGE,
        "raw_root": raw, "archive_root": archives,
        "output_root": tmp_path / "output",
        "argv": ("/opt/esfo/bin/python", "-m", "esfo.topspin_worker"),
    }


def test_container_is_sealed_and_state_persisted_before_removal(paths, monkeypatch):
    daemon = LocalDocker()
    monkeypatch.setattr(guard, "_docker_command", daemon)
    def logs(cid, root):
        assert cid == CID
        assert (root / "container_state.json").is_file()
        assert all(args[0] != "rm" for args in daemon.commands)
    monkeypatch.setattr(guard, "_record_logs", logs)

    result = guard.run_topspin_scene_container(**paths)
    args = daemon.create
    assert args[args.index("--memory") + 1] == "27917287424"
    assert args[args.index("--memory-swap") + 1] == "27917287424"
    for flag in ("--read-only", "--pull=never", "--init", "--cgroupns=private",
                 "--restart=no", "--network=none", "--cap-drop=ALL"):
        assert flag in args
    assert IMAGE in args
    for target in ("/input/raw", "/input/archives"):
        assert any(arg.endswith(
            f"target={target},readonly,bind-propagation=rprivate,bind-recursive=readonly",
        ) for arg in args)
    assert any(arg.endswith("/output/worker,target=/output") for arg in args)
    assert args[-3:] == paths["argv"]
    assert result["status"] == "completed"
    assert result["outcome"] == "worker_exited_zero"
    assert result["container_removed"]
    assert result["deadline_unix_ns"] - result["started_unix_ns"] == 86_400_000_000_000
    assert json.loads((paths["output_root"] / "container_result.json").read_text()) == result
    with pytest.raises(FileExistsError):
        guard.run_topspin_scene_container(**paths)
    assert sum(command[0] == "create" for command in daemon.commands) == 1


@pytest.mark.parametrize("kwargs, outcome, kills", [
    ({"timeout": True}, "resource_timeout", True),
    ({"exit_code": 137, "watchdog": True}, "resource_timeout", False),
    ({"exit_code": 137, "oom": True}, "resource_oom", False),
    ({"exit_code": 137, "oom_in_trailer": True}, "resource_oom", False),
    ({"exit_code": 137}, "worker_nonzero_or_unconfirmed", False),
    ({"invalid_limit": True}, "supervisor_failure", False),
])
def test_resource_failures_not_inferred_from_exit_code(paths, monkeypatch, kwargs, outcome, kills):
    daemon = LocalDocker(**kwargs)
    monkeypatch.setattr(guard, "_docker_command", daemon)
    monkeypatch.setattr(guard, "_record_logs", lambda *_: None)
    result = guard.run_topspin_scene_container(**paths)
    assert result["status"] == "failed"
    assert result["outcome"] == outcome
    assert result["container_removed"]
    assert any(args[0] == "kill" for args in daemon.commands) == kills
    assert any(args[0] == "start" for args in daemon.commands) == (not daemon.invalid_limit)
    assert result["cgroup_memory_peak_bytes"] == (
        guard.TOPSPIN_MEMORY_BYTES if daemon.oom_in_trailer else None
    )


def test_preserve_owned_stopped_container_if_log_extraction_fails(paths, monkeypatch):
    daemon = LocalDocker()
    monkeypatch.setattr(guard, "_docker_command", daemon)
    def logs(*_args):
        raise OSError("unavailable logs")
    monkeypatch.setattr(guard, "_record_logs", logs)
    result = guard.run_topspin_scene_container(**paths)
    assert result["status"] == "failed"
    assert result["container_id"] == CID and not result["container_removed"]
    assert result["docker_state"]["Running"] is False
    assert "unavailable logs" in result["cleanup_error"]
    assert all(args[0] != "rm" for args in daemon.commands)


def test_require_real_effective_memory_control(tmp_path):
    memory = tmp_path / "memory.max"
    swap = tmp_path / "memory.swap.max"
    with pytest.raises(RuntimeError, match="unavailable"):
        guard.assert_topspin_container_memory_limit(tmp_path)
    memory.write_text("max\n")
    swap.write_text("0\n")
    with pytest.raises(RuntimeError, match="mismatch"):
        guard.assert_topspin_container_memory_limit(tmp_path)
    memory.write_text(str(guard.TOPSPIN_MEMORY_BYTES) + "\n")
    guard.assert_topspin_container_memory_limit(tmp_path)
    swap.write_text("1\n")
    with pytest.raises(RuntimeError, match="mismatch"):
        guard.assert_topspin_container_memory_limit(tmp_path)


def test_sh_watchdog_syntax():
    subprocess.run(("/bin/sh", "-n", "-c", guard._IN_CONTAINER_WATCHDOG), check=True)
