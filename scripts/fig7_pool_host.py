"""4070 host supervisor for a single, independently scoped Eq.(2) pool comparison."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess as sp
import time

BASE = Path("/home/azumayudai/Desktop/ws_snn/eSfO-paper-faithful")
ROOT = BASE / "runs/topspin/fig7-eq2-corner-neighbors-v1"
CONTROL = ROOT.parent / "fig7-metric-units-v1"
TOPSPIN = BASE.parent / "datasets/TOPSPIN_v1"
SCENE = "hubble-diagonal-fast"
IMAGE = "sha256:6d9c5c449d944d4896706ae241680183e08ba04536c36b3004f8e014c898ff60"
DOCKER = ["docker", "--host", "unix:///var/run/docker.sock"]
NAME = "esfo-fig7-eq2-corner-neighbors-v1"
GIB = 1 << 30
PY = "/opt/esfo-python/bin/python3.10"
DRIVER_NAME = "run_fig7_density_pool.py"
ENTRY = "/" + DRIVER_NAME
CONTROL_FILES = [
    "control_db.json", "ms/frontend/summary.json", "ms/backend/backend_summary.json",
    *("ms/frontend/" + n + ".npz" for n in ("views", "raw_eq4_observations", "track_ages", "window_support")),
    *("ms/backend/work/03_colmap_execute/" + n for n in ("all_pairs.txt", "database.db")),
]

# Read, hash, and execute exactly the same bytes; the single-file mount is read-only.
LAUNCH = """import hashlib,pathlib,sys
pin,name,*args=sys.argv[1:]; data=pathlib.Path(name).read_bytes()
if hashlib.sha256(data).hexdigest()!=pin: raise RuntimeError('driver digest mismatch')
if pathlib.Path.cwd()!=pathlib.Path('/tmp') or not sys.flags.isolated: raise RuntimeError('unsafe import environment')
sys.path.insert(0,'/opt/esfo')
import esfo
if pathlib.Path(esfo.__file__).resolve().parent!=pathlib.Path('/opt/esfo/esfo'): raise RuntimeError('unexpected package')
sys.argv=[name,*args]
exec(compile(data,name,'exec'),{'__name__':'__main__','__file__':name})
"""


def output(*argv):
    return sp.check_output(argv, text=True, timeout=25).strip()


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def write_new(name, value):
    with (ROOT / name).open("x", encoding="utf8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")


def bind(src, dest):
    if not src.is_file() or src.is_symlink():
        raise ValueError(f"missing or indirect input file: {src}")
    return ["--mount", f"type=bind,src={src.resolve(strict=True)},dst={dest},readonly"]


def common(pin):
    here = Path(__file__).resolve()
    driver = here.with_name(DRIVER_NAME)
    if not re.fullmatch("[a-f0-9]{64}", pin) or hashlib.sha256(driver.read_bytes()).hexdigest() != pin:
        raise ValueError("staged driver SHA-256 differs")
    if output(*DOCKER, "image", "inspect", "-f", "{{.Id}}", IMAGE) != IMAGE:
        raise ValueError("pinned image is unavailable")
    return driver, dict(driver_sha256=pin,image=IMAGE,supervisor_sha256=hashlib.sha256(here.read_bytes()).hexdigest())


def create(name, mounts, pin, options, *, seconds):
    return [*DOCKER, "create", "--name", name, "--label", "org.esfo.eq2pool=v1", "--pull=never",
            "--init", "--network=none", "--read-only", "--restart=no", "--cgroupns=private",
            "--memory=26g", "--memory-swap=26g", "--cap-drop=ALL", "--security-opt=no-new-privileges",
            "--user", f"{os.getuid()}:{os.getgid()}", "--tmpfs", "/tmp:rw,nosuid,nodev,mode=1777",
            "--env", "HOME=/tmp", "--workdir", "/tmp", "--entrypoint", "/usr/bin/timeout", *mounts,
            IMAGE, "--kill-after=5", str(seconds), PY, "-I", "-B", "-c", LAUNCH, pin, ENTRY, *options]


def preflight(pin):
    driver, expected = common(pin)
    receipt = driver.with_name("fig7_pool_preflight.json")
    if receipt.exists():
        raise FileExistsError(receipt)
    os.umask(0o077)
    argv = create(NAME+"-test", bind(driver, ENTRY), pin, ["--self-test"], seconds=900)
    cid = output(*argv)
    if not re.fullmatch("[a-f0-9]{64}", cid):
        raise RuntimeError("invalid container ID")
    try:
        res = sp.run([*DOCKER,"start","-a",cid], capture_output=True, text=True, timeout=930)
        res.check_returncode()
        if output(*DOCKER,"inspect","-f","{{.State.ExitCode}}",cid) != "0":
            raise RuntimeError("failed worker self-test: " + res.stderr[-1400:])
        report = json.loads(res.stdout.strip().splitlines()[-1])
        if report.get("status") != "passed":
            raise RuntimeError(f"failed driver self-test: {report}")
    finally:
        sp.run([*DOCKER,"rm","-f",cid], check=True, timeout=45, stdout=sp.DEVNULL)
    record = dict(**expected, end=utc(), status="passed", result=report, container=cid, removed=True, command=argv)
    with receipt.open("x", encoding="utf8") as fh:
        json.dump(record,fh,indent=2,sort_keys=True)
        fh.write("\n")
    print(json.dumps(record),flush=True)
    return 0


def authority(driver, expected, blob):
    if not re.fullmatch("[0-9a-f]{40}", blob):
        raise ValueError("invalid approval git blob pin")
    prepath, apprpath = (driver.with_name(f) for f in ("fig7_pool_preflight.json","fig7_pool_approval.json"))
    if prepath.is_symlink() or apprpath.is_symlink():
        raise ValueError("indirect authority")
    pre = json.loads(prepath.read_bytes())
    if (any(pre.get(k)!=v for k,v in expected.items()) or pre.get("status")!="passed"
            or pre.get("removed") is not True or pre.get("result",{}).get("status")!="passed"):
        raise ValueError("matching fixed-image preflight missing")
    contents = apprpath.read_bytes()
    observed_blob = hashlib.sha1(b"blob "+str(len(contents)).encode("ascii")+bytes([0])+contents).hexdigest()
    if observed_blob!=blob:
        raise ValueError("approval file does not match committed blob pin")
    appr = json.loads(contents)
    if (set(appr)!={"driver_sha256","root","revision"} or appr["driver_sha256"]!=expected["driver_sha256"]
            or appr["root"]!=ROOT.name or not re.fullmatch("[0-9a-f]{40}",appr["revision"])):
        raise ValueError("approval does not bind the fixed study")
    return dict(approval=appr, approval_blob=blob, preflight_sha256=hashlib.sha256(prepath.read_bytes()).hexdigest())


def execute(pin, blob):
    driver, expected = common(pin)
    permit = authority(driver, expected, blob)
    if any((CONTROL / ("ms/backend/work/03_colmap_execute/database.db" + suffix)).exists()
           for suffix in ("-wal", "-shm", "-journal")):
        raise RuntimeError("archived control database is not terminal")
    raw = TOPSPIN / "raw_paper_verified"
    mount = bind(driver, ENTRY) + bind(raw / "acquisition_audit.json", "/input/raw/acquisition_audit.json")
    for name in ("events.npz", "meta.json", "calib.txt", ".topspin_provenance.json"):
        mount += bind(raw / SCENE / name, "/input/raw/" + SCENE + "/" + name)
    archive = SCENE + ".tar.gz"
    mount += bind(TOPSPIN / "archives" / archive, "/input/archives/" + archive)
    for name in CONTROL_FILES:
        mount += bind(CONTROL / name, "/control/" + name)
    if output(*DOCKER, "ps", "-aq", "--no-trunc", "--filter", "name=^/" + NAME + "$"):
        raise RuntimeError("a container already owns the study name; not touching it")
    os.umask(0o077)
    ROOT.mkdir(exist_ok=False)  # sole fresh attempt; never replace or resume old output
    argv = create(NAME, [*mount, "--mount",f"type=bind,src={ROOT},dst=/out"], pin,
                  ["--raw-root","/input/raw","--archive-root","/input/archives","--control-root","/control",
                   "--output","/out/corner_events","--image-id",IMAGE], seconds=1800)
    write_new("host_attempt.json", {"start":utc(), **expected, **permit, "command":argv})
    start = time.monotonic()
    cid, reason, state, removed = None, None, {}, None
    try:
        if shutil.disk_usage(ROOT).free < 20 * GIB:
            raise RuntimeError("prelaunch_disk_guard")
        cid = output(*argv)
        if not re.fullmatch("[a-f0-9]{64}", cid):
            cid = None
            raise RuntimeError("invalid container ID")
        output(*DOCKER, "start", cid)
        while True:
            state = json.loads(output(*DOCKER, "inspect", "-f", "{{json .State}}", cid))
            if not state["Running"]:
                break
            if int(output("du", "-sB1", str(ROOT)).split()[0]) >= 12*GIB or shutil.disk_usage(ROOT).free < 20*GIB:
                reason = "disk_guard"
            elif time.monotonic() - start >= 1800:
                reason = "wall_limit"
            if reason:
                sp.run([*DOCKER, "kill", cid], timeout=25, check=True, stdout=sp.DEVNULL)
            time.sleep(2)
        if reason is None:
            if state.get("OOMKilled"):
                reason = "oom"
            elif state.get("ExitCode") == 124:
                reason = "wall_limit"
            elif state.get("ExitCode") != 0:
                reason = "execution_error"
            elif not (ROOT / "corner_events/comparison.json").is_file():
                reason = "missing_terminal_report"
    except BaseException as exc:
        reason = reason or f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if cid:
            try:
                with (ROOT / "run.log").open("xb") as logs:
                    sp.run([*DOCKER, "logs", cid], stdout=logs, stderr=sp.STDOUT, timeout=30)
            finally:
                removed = sp.run([*DOCKER, "rm", "-f", cid], timeout=45, stdout=sp.DEVNULL).returncode == 0
                if not removed:
                    reason = (reason + "; " if reason else "") + "container_removal_unconfirmed"
        receipt = dict(end=utc(), elapsed_s=round(time.monotonic()-start, 2), container=cid,
                       removed=removed, exit_code=state.get("ExitCode"), oom=state.get("OOMKilled"),
                       censor_or_error=reason)
        write_new("host_resource.json", receipt)
        print(json.dumps(receipt), flush=True)
    return int(reason is not None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--driver-sha256", required=True)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--self-test", action="store_true", help="synthetic only; no public data mounted")
    modes.add_argument("--approval-blob", help="git blob SHA-1 of the separately committed adjacent approval")
    args = parser.parse_args()
    def interrupt(signum, _frame):
        raise InterruptedError(f"host received signal {signum}")
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, interrupt)
    raise SystemExit(preflight(args.driver_sha256) if args.self_test else execute(args.driver_sha256,args.approval_blob))
