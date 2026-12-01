#!/usr/bin/env bash
# 4070PC orchestration for the separately reviewed, fixed Fig. 7 diagnostic.
set -euo pipefail
umask 077
export LC_ALL=C PYTHONNOUSERSITE=1
unset PYTHONHOME

[[ $# == 1 && -n "$1" ]] || { printf 'usage: %s BASE_REPO\n' "$0" >&2; exit 64; }
repo=$(realpath -e -- "$1")
work=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd -- "$work"
[[ $(uname -s) == Linux && "$work" != "$repo" && "$repo" != *,* && "$work" != *,* ]]
root="$repo/runs/topspin/figure7-positive-v1"
monitor="$repo/runs/topspin/figure7-positive-monitor-v1"
python="$repo/.venv/bin/python"
dataset="$(dirname -- "$repo")/datasets/TOPSPIN_v1"
baseline="$repo/runs/reproduction_evidence/gate_e/48ca751"
test_deps="$repo/runs/topspin/review-v2-preflight-r2/test_deps"
native=62cf9a5349df0c725a18a3a8afb0d284a5d280e0004b8b27d754ae2780f473a8
docker=(docker --host unix:///var/run/docker.sock)
export PYTHONPATH="$work"

[[ ! -e "$root" && ! -L "$root" && -x "$python" && -d "$test_deps" ]]
mkdir -- "$monitor"
stage=authorization
say() { printf '%s %s\n' "$(date -Is)" "$*"; }
trap 'rc=$?; say "exit=$rc stage=$stage"; printf "%s %s\n" "$rc" "$stage" > "$monitor/terminal.tmp"; mv -- "$monitor/terminal.tmp" "$monitor/terminal"' EXIT
say "stage=$stage"
rev=$(git rev-parse HEAD)
source=$("$python" -B -c '
from pathlib import Path
import sys
from scripts.run_topspin import _check_authorizations, _clean_identity
r = Path.cwd()
i = _clean_identity(r)
_check_authorizations(r, "figure7", i, None, Path(sys.argv[1]))
print(i["source_tree_sha256"])
' "$root")
[[ "$("${docker[@]}" image inspect -f '{{.Id}}' esfo-colmap:3.9.1-cpu)" == sha256:05e37ea64e73868a25ee09c32f61e060ab2ba3c51f283a01913f5bec3c10ef49 ]]
[[ -z "$("${docker[@]}" ps -a --filter label=org.esfo.topspin.attempt --format '{{.ID}}')" ]]

stage=build
say "stage=$stage revision=$rev source=$source"
tag="esfo-topspin-cpu:${rev:0:12}"
git archive "$rev" | "${docker[@]}" build -f containers/topspin-cpu/Dockerfile \
    --build-arg "ESFO_GIT_REVISION=$rev" --build-arg "ESFO_SOURCE_SHA256=$source" \
    -t "$tag" - > "$monitor/build.log" 2>&1
image=$("${docker[@]}" image inspect -f '{{.Id}}' "$tag")
printf '%s\n' "$image" > "$monitor/image.id"
"$python" -B -c 'from pathlib import Path; import sys; from scripts.run_topspin import _clean_identity, _verify_image; _verify_image(sys.argv[1], _clean_identity(Path.cwd()))' "$image"

stage=tests
say "stage=$stage image=$image"
limits=(--rm --init --pull=never --network=none --restart=no --read-only --cap-drop=ALL
    --security-opt=no-new-privileges --cgroupns=private --memory 27917287424 --memory-swap 27917287424
    --user "$(id -u):$(id -g)" --tmpfs /tmp:rw,nosuid,nodev,mode=1777 --env HOME=/tmp
    --workdir /opt/esfo --entrypoint /usr/bin/timeout)
mkdir -- "$monitor/test_report"
"${docker[@]}" run "${limits[@]}" --env PYTHONPATH=/opt/esfo:/test_deps --env PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
    --env RUN_ESFO_GATE_D_CANONICAL_FRONTEND=1 --env RUN_ESFO_GATE_D_SYNTHETIC=1 \
    --mount "type=bind,source=$test_deps,target=/test_deps,readonly" \
    --mount "type=bind,source=$monitor/test_report,target=/test_report" \
    --mount "type=bind,source=$work/containers/colmap-3.9.1,target=/opt/esfo/containers/colmap-3.9.1,readonly" \
    "$image" --kill-after=15s 20m /opt/esfo-python/bin/python3.10 -B -m pytest -q -p no:cacheprovider \
    --junitxml=/test_report/junit.xml > "$monitor/pytest.log" 2>&1
"$python" -B - "$monitor/test_report/junit.xml" <<'PY'
import sys
import xml.etree.ElementTree as ET

cases = ET.parse(sys.argv[1]).findall(".//testcase")
assert cases and not any(case.find("failure") is not None or case.find("error") is not None for case in cases)
for suite in ("test_efast_native", "test_association_time_index", "test_topspin_eq4_audit",
              "test_topspin_worker", "test_topspin_batch", "test_topspin_review_report"):
    selected = [case for case in cases if case.get("classname", "").split(".")[-1] == suite]
    assert selected and not any(case.find("skipped") is not None for case in selected), suite
PY

stage=synthetic
say "stage=$stage"
mkdir -- "$monitor/empty_archive"
"$python" -B - "$image" "$baseline/fixture" "$monitor" <<'PY'
from pathlib import Path
import sys
from esfo.topspin_supervisor import run_topspin_scene_container

image, fixture, output = sys.argv[1:]
root = Path(output)
result = run_topspin_scene_container(
    scene_name="gate-e-distorted-raw-v1", image_id=image, raw_root=Path(fixture),
    archive_root=root / "empty_archive", output_root=root / "synthetic",
    argv=["/opt/esfo-python/bin/python3.10", "-m", "scripts.run_topspin_distorted_fixture",
          "execute", "--image-id", image],
)
if result["outcome"] != "worker_exited_zero" or result["container_removed"] is not True:
    raise SystemExit("synthetic preflight failed or did not clean up")
PY
"$python" -B -m scripts.compare_efast_native_sidecar --python-attempt "$baseline/attempt" \
    --native-attempt "$monitor/synthetic" > "$monitor/synthetic_comparison.json"
jq -e --arg image "$image" --arg native "$native" '.status == "exact_match" and .public_data_used == false
    and .fixture_semantic_sha256 == "6f6ed424b40eeb0894fe0ba6f2a38d27038941aca1966c1528627a28fc2e827b"
    and .baseline.verified_stage_outputs == 28 and .native.verified_stage_outputs == 29
    and .native.image_id == $image and .native.extension_sha256 == $native' \
    "$monitor/synthetic_comparison.json" >/dev/null

stage=figure7
say "stage=$stage"
# The launcher reserves the fresh output directory atomically.
"$python" -B -m scripts.run_topspin run --scope figure7 --raw-root "$dataset/raw_paper_verified" \
    --archive-root "$dataset/archives" --run-root "$root" --image-id "$image" \
    > "$monitor/launcher.json" 2> "$monitor/launcher.stderr.log"
jq -e '.scope == "figure7" and .terminal == true and .scene_denominator == 1
    and .scene_order == ["hubble-diagonal-fast"]
    and .scenes["hubble-diagonal-fast"].blocks_next_scene == false' "$root/summary.json" >/dev/null
[[ -z "$("${docker[@]}" ps -a --filter label=org.esfo.topspin.attempt --format '{{.ID}}')" ]]

stage=report
say "stage=$stage"
"${docker[@]}" run "${limits[@]}" --mount "type=bind,source=$root,target=/verified_run,readonly" \
    "$image" --kill-after=15s 20m /opt/esfo-python/bin/python3.10 -B -m scripts.report_topspin_review \
    --scope figure7 --run-root /verified_run > "$monitor/report.tmp" 2> "$monitor/report.stderr.log"
mv -- "$monitor/report.tmp" "$monitor/report.json"
[[ -z "$("${docker[@]}" ps -a --filter label=org.esfo.topspin.attempt --format '{{.ID}}')" ]]
stage=shared_tracks
say "stage=$stage"
"$python" -B artifacts/gate_e/diagnose_shared_track_support.py --scope figure7 \
    --run-root "$root" --report "$monitor/report.json" > "$monitor/shared_tracks.tmp"
mv -- "$monitor/shared_tracks.tmp" "$monitor/shared_tracks.json"
stage=finished
