"""Guard a separate, once-only exploratory Fig.7 metric study on the 4070 host."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess as sp
import time

BASE = Path("/home/azumayudai/Desktop/ws_snn/eSfO-paper-faithful")
ROOT = BASE / "runs/topspin/fig7-metric-units-v1"
PRE = BASE / "runs/reproduction_evidence"
PARENT = "sha256:4ace057d43b16edb62355407c6928f53f01ecde5fcdf67d34c0011a8efaec996"
SCENE = "hubble-diagonal-fast"
PY = "/opt/esfo-python/bin/python3.10"
DOCKER = ["docker", "--host", "unix:///var/run/docker.sock"]
GIB = 1 << 30


def out(*argv):
    return sp.check_output(argv, text=True).strip()


def put(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def tick():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def bind(src, dst, readonly=True):
    return ["--mount", f"type=bind,src={src.resolve(strict=True)},dst={dst}" + (",readonly" if readonly else "")]


def run(unit, image):
    raw = BASE.parent / "datasets/TOPSPIN_v1/raw_paper_verified"
    archive = BASE.parent / "datasets/TOPSPIN_v1/archives" / (SCENE + ".tar.gz")
    old = BASE / "runs/topspin/figure7-positive-v1/scenes" / SCENE / "worker/work/02_frontend"
    arm = ROOT / unit
    arm.mkdir()
    name = f"esfo-fig7-metric-v1-{unit}"
    if shutil.disk_usage(arm).free < 20 * GIB:
        put(arm / "resource.json", {"container": None, "removed": None, "finish": tick(),
            "elapsed_s": 0, "exit_code": None, "oom": False, "censor_or_error": "prelaunch_disk_guard"})
        return False
    mount = (bind(raw / "acquisition_audit.json", "/input/raw/acquisition_audit.json")
             + bind(raw / SCENE, "/input/raw/" + SCENE)
             + bind(archive, "/input/archives/" + archive.name)
             + bind(arm, "/out", False))
    baseline = []
    if unit == "ms":
        mount += bind(old, "/old")
        baseline = ["--baseline-eq4", "/old/raw_eq4_observations.npz",
                    "--baseline-views", "/old/views.npz"]
    front = [PY, "-B", "-m", "esfo.metric_scale_frontend", "--unit", unit,
             "--raw-root", "/input/raw", "--archive-root", "/input/archives",
             "--output", "/out/frontend", *baseline]
    back = [PY, "-B", "-m", "esfo.metric_scale_backend", "--frontend", "/out/frontend",
            "--output", "/out/backend", "--image-id", image]
    import shlex
    # The in-container deadline continues running even if the SSH client or host monitor exits.
    argv = [*DOCKER, "create", "--name", name, "--label", "org.esfo.fig7metric=v1",
            "--pull=never", "--network=none", "--init", "--restart=no", "--read-only",
            "--cgroupns=private", "--memory=26g", "--memory-swap=26g",
            "--cap-drop=ALL", "--security-opt=no-new-privileges",
            "--user", f"{os.getuid()}:{os.getgid()}", "--tmpfs", "/tmp:rw,nosuid,nodev,mode=1777",
            "--env", "HOME=/tmp", "--entrypoint", "/usr/bin/timeout", *mount, image,
            "--kill-after=5", "1800", "/bin/sh", "-ec", shlex.join(front) + " && exec " + shlex.join(back)]
    put(arm / "attempt.json", {"start": tick(), "unit": unit, "image": image, "command": argv})
    cid = out(*argv)
    if not re.fullmatch("[a-f0-9]{64}", cid):
        raise RuntimeError("invalid container id")
    cause = None
    started = time.monotonic()
    try:
        sp.run([*DOCKER, "start", cid], check=True, stdout=sp.DEVNULL)
        while True:
            state = json.loads(out(*DOCKER, "inspect", "-f", "{{json .State}}", cid))
            if not state["Running"]:
                break
            size = int(out("du", "-sB1", str(arm)).split()[0])
            if size >= 12 * GIB or shutil.disk_usage(arm).free < 20 * GIB:
                cause = "disk_guard"
            elif time.monotonic() - started > 1800:
                cause = "wall_limit"
            if cause:
                sp.run([*DOCKER, "kill", cid], check=False, stdout=sp.DEVNULL)
            time.sleep(2)
        with (arm / "run.log").open("xb") as f:
            sp.run([*DOCKER, "logs", cid], stdout=f, stderr=sp.STDOUT, check=True)
        if state["OOMKilled"]:
            cause = "oom"
        elif state["ExitCode"] == 124:
            cause = "wall_limit"
        elif cause is None and state["ExitCode"] != 0:
            cause = "execution_error"
        if cause is None and not (arm / "backend/backend_summary.json").is_file():
            cause = "missing_terminal_report"
    finally:
        sp.run([*DOCKER, "rm", "-f", cid], check=True, stdout=sp.DEVNULL)
    receipt = dict(container=cid, removed=True, finish=tick(), elapsed_s=time.monotonic()-started,
                   exit_code=state["ExitCode"], oom=state["OOMKilled"], censor_or_error=cause)
    put(arm / "resource.json", receipt)
    print(unit, json.dumps(receipt), flush=True)
    return cause is None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "run"])
    parser.add_argument("review_revision")
    parser.add_argument("--approval-commit", help="direct child with review receipt; required for public run")
    args = parser.parse_args()
    os.umask(0o077)
    rev = out("git", "rev-parse", "HEAD")
    if (not re.fullmatch("[0-9a-f]{40}", args.review_revision) or rev != args.review_revision
            or out("git", "status", "--porcelain") or not BASE.is_dir()):
        raise RuntimeError("review identity / clean checkout / host mismatch")
    preflight = PRE / ("metric-units-pre-" + rev)
    if args.mode == "prepare":
        from esfo.provenance import source_tree_hash
        preflight.mkdir()
        parent_tag = "esfo-topspin-cpu:arxiv-v1-01b051b5d2"
        def parent_id():
            return out(*DOCKER, "image", "inspect", "-f", "{{.Id}}", parent_tag)
        if parent_id() != PARENT:
            raise RuntimeError("incorrect parent")
        source = source_tree_hash(".")
        tag = "esfo-fig7-metric:" + rev[:12]
        with (preflight / "build.log").open("xb") as log, sp.Popen(["git", "archive", rev], stdout=sp.PIPE) as arc:
            sp.run([*DOCKER, "build", "--network=none", "--pull=false", "--build-arg", "REVISION="+rev,
                    "--build-arg", "SOURCE="+source, "-t", tag, "-f", "containers/topspin-cpu/Dockerfile.metric", "-"],
                   stdin=arc.stdout, stdout=log, stderr=sp.STDOUT, check=True)
            if arc.wait() or parent_id() != PARENT:
                raise RuntimeError("unexpected build inputs")
        image = out(*DOCKER, "image", "inspect", "-f", "{{.Id}}", tag)
        deps = BASE / "runs/topspin/review-v2-preflight-r2/test_deps"
        with (preflight / "pytest.log").open("xb") as log:
            sp.run([*DOCKER, "run", "--rm", "--init", "--network=none", "--read-only",
                    "--memory=26g", "--memory-swap=26g", "--user", f"{os.getuid()}:{os.getgid()}",
                    "--tmpfs", "/tmp:rw,nosuid,nodev,mode=1777", "-e", "HOME=/tmp",
                    "-e", "PYTHONPATH=/opt/esfo:/test_deps", "-e", "PYTEST_DISABLE_PLUGIN_AUTOLOAD=1",
                    "-e", "RUN_ESFO_GATE_D_CANONICAL_FRONTEND=1", "-e", "RUN_ESFO_GATE_D_SYNTHETIC=1",
                    *bind(deps, "/test_deps"), "--entrypoint", "/usr/bin/timeout", image, "1200",
                    PY, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider"],
                   stdout=log, stderr=sp.STDOUT, check=True)
        from esfo.topspin_supervisor import run_topspin_scene_container
        from scripts.compare_efast_native_sidecar import compare
        fixture = PRE / "gate_e/48ca751"
        empty = preflight / "empty_archives"
        empty.mkdir()
        outcome = run_topspin_scene_container(
            scene_name="gate-e-distorted-raw-v1", image_id=image, raw_root=fixture / "fixture",
            archive_root=empty, output_root=preflight / "synthetic",
            argv=[PY, "-m", "scripts.run_topspin_distorted_fixture", "execute", "--image-id", image])
        if outcome["outcome"] != "worker_exited_zero" or outcome["container_removed"] is not True:
            raise RuntimeError("synthetic worker failed")
        comparison = compare(fixture / "attempt", preflight / "synthetic")
        put(preflight / "synthetic_comparison.json", comparison)
        if (comparison["status"] != "exact_match" or comparison["public_data_used"] is not False
                or comparison["native"]["image_id"] != image):
            raise RuntimeError("synthetic equivalence not established")
        put(preflight / "passed.json", {"revision": rev, "source": source, "image": image,
            "parent": PARENT, "end": tick(), "tests_sha256": hashlib.sha256(
                (preflight / "pytest.log").read_bytes()).hexdigest()})
        return
    receipt = json.loads((preflight / "passed.json").read_text())
    if receipt["revision"] != rev or receipt["parent"] != PARENT:
        raise RuntimeError("wrong preflight")
    child = args.approval_commit or ""
    receipt_path = "artifacts/gate_e/fig7_metric_public_approval.json"
    if (not re.fullmatch("[a-f0-9]{40}", child) or out("git", "rev-parse", child+"^") != rev
            or out("git", "diff", "--name-only", rev, child) != receipt_path):
        raise RuntimeError("expected a single-purpose approval commit directly following the reviewed revision")
    approval = json.loads(out("git", "show", child+":"+receipt_path))
    if approval != {"review_head":rev, "protocol":"fig7_metric_scale_protocol",
                    "root":ROOT.name, "scene":SCENE, "units":["ms","s","us"],
                    "codex_approved":True, "claude_code_approved":True}:
        raise RuntimeError("approval does not bind the specified study")
    ROOT.mkdir()
    put(ROOT / "preflight.json", receipt)
    put(ROOT / "authority.json", {"commit": child, **approval})
    for unit in ("ms", "s", "us"):
        finished = run(unit, receipt["image"])
        if unit == "ms":
            if not finished:
                raise RuntimeError("reference condition did not finish; halt")
            sp.run(["python3", "scripts/check_fig7_metric_control.py", str(ROOT/unit)], check=True)
            archived = BASE / "runs/topspin/figure7-positive-v1/scenes" / SCENE / "worker"
            with (ROOT / "control_db.json").open("x") as f:
                sp.run(["python3", "scripts/check_fig7_metric_db.py", str(ROOT/unit), str(archived)],
                       check=True, stdout=f)
    if out(*DOCKER, "ps", "-aq", "--filter", "label=org.esfo.fig7metric=v1"):
        raise RuntimeError("unexpected remaining metric container")
    put(ROOT / "finished.json", {"finished": tick(), "remaining_study_containers": 0})


if __name__ == "__main__":
    main()
