"""Docker lifecycle and aggregate resource guard for one TOPSPIN scene.

All method work, including COLMAP and its descendants, must execute inside
this one container. The guard does not select scenes or retry any attempt.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import re
import secrets
import subprocess
import time
from typing import Any, Sequence

from .provenance import atomic_write_json


TOPSPIN_MEMORY_BYTES = 26 * 1024**3
TOPSPIN_WALL_SECONDS = 24 * 60 * 60
_CONTROL_TIMEOUT_SECONDS = 30
_DOCKER = ("docker", "--host", "unix:///var/run/docker.sock")
_CONTAINER_ID = re.compile(r"[0-9a-f]{64}")
_IMAGE_ID = re.compile(r"sha256:[0-9a-f]{64}")
_SCENE_NAME = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,127}")
_ATTEMPT_LABEL = "org.esfo.topspin.attempt"
_DEADLINE_MARKER = ".esfo-supervisor-deadline"
_MEMORY_TRAILER = ".esfo-supervisor-memory"

# A host timeout must explicitly kill the container: stopping the attached
# CLI cannot stop daemon-owned processes. Also keep a watchdog inside this
# same container, so a lost host supervisor cannot extend the budget.
_IN_CONTAINER_WATCHDOG = r"""
set -eu
deadline_ns=$1
attempt_id=$2
shift 2
supervised_pid=$$
capture_memory() {
    trailer="/output/.esfo-supervisor-memory.$supervised_pid.$1"
    {
        printf 'attempt %s\n' "$attempt_id"
        if read -r peak < /sys/fs/cgroup/memory.peak; then
            printf 'memory_peak_bytes %s\n' "$peak"
        fi
        if [ -r /sys/fs/cgroup/memory.events ]; then
            cat /sys/fs/cgroup/memory.events
        fi
    } > "$trailer" && mv "$trailer" /output/.esfo-supervisor-memory
}
mark_deadline() {
    printf '%s\n' "$attempt_id" > /output/.esfo-supervisor-deadline || :
}
remaining=$((deadline_ns - $(date +%s%N)))
if [ "$remaining" -le 0 ]; then
    mark_deadline
    exit 124
fi
(
    sleep "$(printf '%d.%09d' "$((remaining / 1000000000))" "$((remaining % 1000000000))")"
    mark_deadline
    kill -KILL "$supervised_pid"
) &
watchdog_pid=$!
set +e
"$@" &
worker_pid=$!
wait "$worker_pid"
status=$?
kill "$watchdog_pid" 2>/dev/null
wait "$watchdog_pid" 2>/dev/null
capture_memory exit || :
exit "$status"
"""


def assert_topspin_container_memory_limit(
    cgroup_root: str | Path = "/sys/fs/cgroup",
) -> None:
    """Verify the effective cgroup-v2 limit inside the worker before input."""
    root = Path(cgroup_root)
    try:
        memory = (root / "memory.max").read_text(encoding="ascii").strip()
        swap = (root / "memory.swap.max").read_text(encoding="ascii").strip()
    except OSError as error:
        raise RuntimeError("TOPSPIN cgroup-v2 memory guard unavailable") from error
    if memory != str(TOPSPIN_MEMORY_BYTES) or swap != "0":
        raise RuntimeError(
            f"TOPSPIN cgroup memory guard mismatch: memory.max={memory!r}, "
            f"memory.swap.max={swap!r}"
        )


def _docker_command(
    *arguments: str,
    timeout: float = _CONTROL_TIMEOUT_SECONDS,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        (*_DOCKER, *arguments), check=check, timeout=timeout,
        stdin=subprocess.DEVNULL, capture_output=True, text=True,
    )


def _inspect(container_id: str) -> dict[str, Any]:
    if _CONTAINER_ID.fullmatch(container_id) is None:
        raise ValueError("Docker container ID must be the full immutable ID")
    value = json.loads(_docker_command("container", "inspect", container_id).stdout)
    if not isinstance(value, list) or len(value) != 1:
        raise RuntimeError("Docker container inspect must return one record")
    data = value[0]
    if not isinstance(data, dict) or data.get("Id") != container_id:
        raise RuntimeError("Docker container inspect returned mismatched identity")
    return data


def _bind(source: Path, target: str, *, readonly: bool) -> str:
    if any(character in str(source) for character in ",\r\n"):
        raise ValueError("mount path cannot contain a comma or line break")
    suffix = ",readonly,bind-propagation=rprivate,bind-recursive=readonly" if readonly else ""
    return f"type=bind,source={source},target={target}{suffix}"


def _validate_created(
    data: dict[str, Any], *, image_id: str, name: str, attempt: str,
) -> None:
    host = data["HostConfig"]
    if (data["Image"] != image_id or data["Name"] != f"/{name}"
            or data["Config"]["Labels"].get(_ATTEMPT_LABEL) != attempt):
        raise RuntimeError("Docker scene container identity mismatch")
    if (host["Memory"] != TOPSPIN_MEMORY_BYTES
            or host["MemorySwap"] != TOPSPIN_MEMORY_BYTES
            or host["CgroupnsMode"] != "private"
            or host["NetworkMode"] != "none"
            or host["Privileged"] is not False
            or host["ReadonlyRootfs"] is not True
            or host["RestartPolicy"]["Name"] != "no"
            or data["State"]["Status"] != "created"):
        raise RuntimeError("Docker scene limits were not applied as requested")


def _state(data: dict[str, Any]) -> dict[str, Any]:
    state = data["State"]
    return {
        name: state[name]
        for name in (
            "Status", "Running", "OOMKilled", "ExitCode", "Error",
            "StartedAt", "FinishedAt",
        )
    }


def _outcome(
    state: dict[str, Any], *, timed_out: bool, watchdog_expired: bool,
    memory: dict[str, Any],
) -> str:
    if state["OOMKilled"] is True or memory.get("oom_kill", 0) > 0:
        return "resource_oom"
    if timed_out or watchdog_expired:
        return "resource_timeout"
    if state["Status"] == "exited" and state["ExitCode"] == 0:
        return "worker_exited_zero"
    return "worker_nonzero_or_unconfirmed"


def _stop_exact_container(container_id: str) -> None:
    # Race-safe: a container may finish between inspect and kill.
    if _inspect(container_id)["State"]["Running"]:
        _docker_command("kill", "--signal=KILL", container_id, check=False)
    status = _inspect(container_id)["State"]
    if status["Running"] or status["Status"] not in {"created", "exited", "dead"}:
        raise RuntimeError("unable to confirm the exact scene container has stopped")


def _record_logs(container_id: str, root: Path) -> None:
    with (root / "container.stdout.log").open("xb") as stdout:
        with (root / "container.stderr.log").open("xb") as stderr:
            subprocess.run(
                (*_DOCKER, "logs", container_id), check=True,
                timeout=_CONTROL_TIMEOUT_SECONDS, stdin=subprocess.DEVNULL,
                stdout=stdout, stderr=stderr,
            )


def _read_memory_trailer(worker: Path, attempt: str) -> dict[str, int]:
    path = worker / _MEMORY_TRAILER
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 8192:
        return {}
    try:
        lines = path.read_text(encoding="ascii").splitlines()
    except (OSError, UnicodeError):
        return {}
    if not lines or lines[0] != f"attempt {attempt}":
        return {}
    values = {}
    for line in lines[1:]:
        key, _, value = line.partition(" ")
        if re.fullmatch(r"[0-9]{1,20}", value) and key in {
            "memory_peak_bytes", "low", "high", "max", "oom", "oom_kill",
            "oom_group_kill",
        }:
            if key in values:
                return {}
            values[key] = int(value)
    return values


def run_topspin_scene_container(
    *,
    scene_name: str,
    image_id: str,
    raw_root: str | Path,
    archive_root: str | Path,
    output_root: str | Path,
    argv: Sequence[str],
) -> dict[str, Any]:
    """Run one fresh, sealed resource attempt; do not infer method success.

    The worker sees `/input/raw`, `/input/archives`, and `/output` (host
    `<output_root>/worker`). The supervisor plan is kept outside that mount.
    A worker exit of zero is only an infrastructure result; the caller must
    independently validate the worker's scene result and diagnostics.
    """
    if platform.system() != "Linux":
        raise RuntimeError("TOPSPIN resource cap requires Linux cgroups v2")
    if not isinstance(scene_name, str) or _SCENE_NAME.fullmatch(scene_name) is None:
        raise ValueError("invalid scene name")
    if not isinstance(image_id, str) or _IMAGE_ID.fullmatch(image_id) is None:
        raise ValueError("worker must use a full immutable sha256 Docker image ID")
    if isinstance(argv, (str, bytes)) or not argv or any(
        not isinstance(argument, str) or not argument or "\0" in argument
        for argument in argv
    ):
        raise ValueError("worker argv must contain an executable and nonempty strings")
    if not argv[0].startswith("/"):
        raise ValueError("worker executable must be an absolute in-container path")
    raw, archives = (Path(value).resolve(strict=True) for value in (raw_root, archive_root))
    root = Path(output_root).resolve()
    if not raw.is_dir() or not archives.is_dir():
        raise ValueError("raw and archive roots must be directories")
    for source in (raw, archives):
        if root.is_relative_to(source) or source.is_relative_to(root):
            raise ValueError("input and output roots must not overlap")
    mounts = (
        _bind(raw, "/input/raw", readonly=True),
        _bind(archives, "/input/archives", readonly=True),
        _bind(root / "worker", "/output", readonly=False),
    )
    daemon = _docker_command("info", "--format", "{{.OSType}} {{.CgroupVersion}}")
    if daemon.stdout.strip() != "linux 2":
        raise RuntimeError("local Docker engine must support Linux cgroups v2")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError("supervised TOPSPIN attempt root must be fresh")
    # A concurrent launcher that passed the listing still cannot share this root.
    (root / ".attempt-lock").touch(exist_ok=False, mode=0o600)
    worker = root / "worker"
    worker.mkdir(mode=0o700)

    attempt = secrets.token_hex(16)
    name = f"esfo-topspin-{attempt}"
    started_ns = time.time_ns()
    monotonic_start = time.monotonic()
    deadline_ns = started_ns + TOPSPIN_WALL_SECONDS * 1_000_000_000
    plan = {
        "schema": "esfo-topspin-container-attempt-v1", "scene": scene_name,
        "attempt_id": attempt, "name": name, "image_id": image_id,
        "started_unix_ns": started_ns, "deadline_unix_ns": deadline_ns,
        "wall_limit_s": TOPSPIN_WALL_SECONDS,
        "memory_limit_bytes": TOPSPIN_MEMORY_BYTES,
        "swap_limit_bytes": 0, "worker_argv": list(argv),
    }
    atomic_write_json(root / "container_attempt.json", plan)
    container_id = None
    state = None
    error = None
    cleanup_error = None
    timed_out = False
    removed = False
    try:
        created = _docker_command(
            "create", "--name", name, "--label", f"{_ATTEMPT_LABEL}={attempt}",
            "--init", "--network=none", "--restart=no", "--pull=never",
            "--log-driver=local",
            "--cgroupns=private", "--read-only", "--cap-drop=ALL",
            "--security-opt=no-new-privileges", "--env", "HOME=/tmp",
            "--env", "PYTHONDONTWRITEBYTECODE=1", "--tmpfs",
            "/tmp:rw,nosuid,nodev,mode=1777", "--workdir", "/output",
            "--user", f"{os.getuid()}:{os.getgid()}",
            "--memory", str(TOPSPIN_MEMORY_BYTES),
            "--memory-swap", str(TOPSPIN_MEMORY_BYTES),
            "--mount", mounts[0], "--mount", mounts[1], "--mount", mounts[2],
            "--entrypoint", "/bin/sh", image_id, "-c", _IN_CONTAINER_WATCHDOG,
            "esfo-topspin-watchdog", str(deadline_ns), attempt, *argv,
        )
        observed_id = created.stdout.strip()
        if _CONTAINER_ID.fullmatch(observed_id) is None:
            raise RuntimeError("Docker create did not report a complete container ID")
        atomic_write_json(root / "container_attempt.json", {
            **plan, "unverified_container_id": observed_id,
        })
        created_data = _inspect(observed_id)
        # Do not operate on a CID from stdout until the owned name and label match.
        if (created_data["Name"] != f"/{name}" or
                created_data["Config"]["Labels"].get(_ATTEMPT_LABEL) != attempt):
            raise RuntimeError("Docker create returned an unowned scene container")
        container_id = observed_id
        atomic_write_json(root / "container_attempt.json", {
            **plan, "container_id": container_id,
        })
        _validate_created(created_data, image_id=image_id, name=name, attempt=attempt)
        _docker_command("start", container_id)
        remaining = TOPSPIN_WALL_SECONDS - (time.monotonic() - monotonic_start)
        if remaining <= 0:
            timed_out = True
        else:
            try:
                _docker_command("wait", container_id, timeout=remaining)
            except subprocess.TimeoutExpired:
                timed_out = True
    except (OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as exception:
        error = f"{type(exception).__name__}: {exception}"
    finally:
        if container_id is not None:
            try:
                _stop_exact_container(container_id)
                state = _state(_inspect(container_id))
                # Persist evidence before removing the container; preserve the
                # stopped container if execution metadata cannot be recovered.
                atomic_write_json(root / "container_state.json", state)
                _record_logs(container_id, root)
                _docker_command("rm", container_id)
                removed = True
            except (OSError, RuntimeError, ValueError, KeyError,
                    subprocess.SubprocessError) as exception:
                cleanup_error = f"{type(exception).__name__}: {exception}"

    path = worker / _DEADLINE_MARKER
    watchdog_expired = (
        path.is_file() and not path.is_symlink()
        and path.stat().st_size == len(attempt) + 1
        and path.read_bytes() == (attempt + "\n").encode("ascii")
    )
    memory = _read_memory_trailer(worker, attempt)
    outcome = (
        _outcome(
            state, timed_out=timed_out, watchdog_expired=watchdog_expired, memory=memory,
        )
        if state is not None else "worker_state_unconfirmed"
    )
    if error is not None and outcome not in {"resource_oom", "resource_timeout"}:
        outcome = "supervisor_failure"
    result = {
        **plan, "container_id": container_id, "docker_state": state,
        "outcome": outcome,
        "status": "completed" if outcome == "worker_exited_zero"
        and cleanup_error is None else "failed",
        "host_deadline_reached": timed_out,
        "container_watchdog_expired": watchdog_expired,
        # Kernel cgroup peak includes accounted file cache, not process RSS.
        # On OOM/timeout the trailer may never be written; do not report zero.
        "cgroup_memory_peak_bytes": memory.get("memory_peak_bytes"),
        "cgroup_memory_events": {
            key: value for key, value in memory.items() if key != "memory_peak_bytes"
        },
        "elapsed_s": max(0.0, time.monotonic() - monotonic_start),
        "container_removed": removed, "control_error": error,
        "cleanup_error": cleanup_error,
    }
    atomic_write_json(root / "container_result.json", result)
    return result


__all__ = [
    "TOPSPIN_MEMORY_BYTES", "TOPSPIN_WALL_SECONDS",
    "assert_topspin_container_memory_limit", "run_topspin_scene_container",
]
