#!/usr/bin/env bash
# One fixed, user-requested run. This is process orchestration, not a new evaluator.
set -euo pipefail
umask 077
if [[ $# != 3 || ! "${3:-}" =~ ^[0-9a-f]{40}$ ]]; then
    printf '%s\n' 'usage: preflight_then_run_v2.sh REPO_V1 WORKTREE APPROVAL_COMMIT' >&2
    exit 64
fi

repo=$(realpath -e -- "$1")
work=$(realpath -e -- "$2")
revision=$3
ops=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
preflight="$repo/runs/topspin/review-v2-preflight-r2"
run="$repo/runs/topspin/review-v2-accelerated"
observations="$repo/runs/topspin/review-v2-monitor"
python="$repo/.venv/bin/python"
dataset="$(dirname -- "$repo")/datasets/TOPSPIN_v1"
baseline="$repo/runs/reproduction_evidence/gate_e/48ca751"
docker_cli=(docker --host unix:///var/run/docker.sock)

[[ "$repo" != "$work" && -x "$python" && -f "$ops/run_review_v2_monitored.sh" ]]
[[ ! -e "$run" && ! -L "$run" && ! -e "$observations" && ! -L "$observations" ]]
[[ "$(sha256sum < "$ops/compare_review_v2.py" | cut -d ' ' -f 1)" == 74a2e940f9ede1ad35d4ec796ece0b5025dabce5b602a684968f3bd38bb1a8a7 ]]
mkdir -- "$preflight"
phase=authorized_checkout
stamp() { printf '%s %s\n' "$(date -Is)" "$*"; }
trap 'rc=$?; stamp "orchestration_exit=$rc phase=$phase"; printf "%s\n" "$rc" > "$preflight/orchestration.exit"' EXIT
stamp "phase=$phase"
cd -- "$work"
[[ $(git rev-parse HEAD) == "$revision" && -z $(git status --porcelain) ]]
source_id=$("$python" -B -c 'from pathlib import Path; from scripts.run_topspin import _check_authorizations, _clean_identity; r=Path.cwd(); i=_clean_identity(r); _check_authorizations(r,"review",i,None); print(i["source_tree_sha256"])')
[[ "$source_id" == 9026c4e97ee78af24795e4b0afd7bed595c7c7b9e6b506e1f538facca856f9c5 ]]
[[ "$("${docker_cli[@]}" image inspect -f '{{.Id}}' esfo-colmap:3.9.1-cpu)" == sha256:05e37ea64e73868a25ee09c32f61e060ab2ba3c51f283a01913f5bec3c10ef49 ]]
[[ -z "$("${docker_cli[@]}" ps -a --filter label=org.esfo.topspin.attempt --format '{{.ID}}')" ]]

phase=build
stamp "phase=$phase"
tag="esfo-topspin-cpu:${revision:0:12}"
git archive "$revision" | "${docker_cli[@]}" build -f containers/topspin-cpu/Dockerfile \
    --build-arg "ESFO_GIT_REVISION=$revision" --build-arg "ESFO_SOURCE_SHA256=$source_id" \
    -t "$tag" - > "$preflight/build.log" 2>&1
image=$("${docker_cli[@]}" image inspect -f '{{.Id}}' "$tag")
[[ "$image" =~ ^sha256:[0-9a-f]{64}$ ]]
printf '%s\n' "$image" > "$preflight/image.id"
"$python" -B -c 'from pathlib import Path; import sys; from scripts.run_topspin import _clean_identity, _verify_image; _verify_image(sys.argv[1],_clean_identity(Path.cwd()))' "$image"

phase=same_image_test_suite
stamp "phase=$phase"
# Only test tooling is mounted, never installed into the immutable worker image.
mkdir -- "$preflight/test_deps" "$preflight/test_report"
"$python" -m pip --disable-pip-version-check install --index-url https://pypi.org/simple \
    --only-binary=:all: --no-deps --target "$preflight/test_deps" \
    pytest==8.2.0 iniconfig==2.0.0 packaging==24.0 pluggy==1.5.0 \
    exceptiongroup==1.2.1 tomli==2.0.1 typing-extensions==4.11.0 \
    > "$preflight/test_dependencies.log" 2>&1
"${docker_cli[@]}" run --rm --init --pull=never --network=none --restart=no --read-only \
    --cap-drop=ALL --security-opt=no-new-privileges --cgroupns=private \
    --memory 27917287424 --memory-swap 27917287424 --user "$(id -u):$(id -g)" \
    --tmpfs /tmp:rw,nosuid,nodev,mode=1777 --env HOME=/tmp --workdir /opt/esfo \
    --env PYTHONPATH=/opt/esfo:/test_deps --env PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
    --env RUN_ESFO_GATE_D_CANONICAL_FRONTEND=1 --env RUN_ESFO_GATE_D_SYNTHETIC=1 \
    --mount "type=bind,source=$preflight/test_deps,target=/test_deps,readonly" \
    --mount "type=bind,source=$preflight/test_report,target=/test_report" \
    --mount "type=bind,source=$work/containers/colmap-3.9.1,target=/opt/esfo/containers/colmap-3.9.1,readonly" \
    --entrypoint /usr/bin/timeout "$image" --kill-after=15s 20m \
    /opt/esfo-python/bin/python3.10 -B -m pytest -q -p no:cacheprovider \
    --junitxml=/test_report/junit.xml > "$preflight/pytest.log" 2>&1
"$python" -B - "$preflight/test_report/junit.xml" <<'PY'
import sys
import xml.etree.ElementTree as ET

root = ET.parse(sys.argv[1]).getroot()
cases = root.findall(".//testcase")
assert cases and not any(it.find("failure") is not None or it.find("error") is not None for it in cases)
for module in ("test_efast_native", "test_association_time_index", "test_topspin_eq4_audit", "test_topspin_worker"):
    selected = [it for it in cases if it.get("classname", "").split(".")[-1] == module]
    assert selected and not any(it.find("skipped") is not None for it in selected), module
print("Full same-image pytest passed:", len(cases), "cases; required suites unskipped")
PY

phase=synthetic_preflight
stamp "phase=$phase"
mkdir -- "$preflight/empty_archive"
"$python" -B - "$image" "$baseline/fixture" "$preflight" <<'PY'
from pathlib import Path
import sys
from esfo.topspin_supervisor import run_topspin_scene_container

image, fixture, work = sys.argv[1:]
root = Path(work)
result = run_topspin_scene_container(
    scene_name="gate-e-distorted-raw-v1", image_id=image, raw_root=fixture,
    archive_root=root / "empty_archive", output_root=root / "attempt",
    argv=["/opt/esfo-python/bin/python3.10", "-m", "scripts.run_topspin_distorted_fixture",
          "execute", "--image-id", image],
)
if result["outcome"] != "worker_exited_zero" or result["container_removed"] is not True:
    raise SystemExit("synthetic preflight container did not finish and clean up")
PY
"$python" -B -m scripts.compare_efast_native_sidecar \
    --python-attempt "$baseline/attempt" --native-attempt "$preflight/attempt" \
    > "$preflight/synthetic_comparison.json"
jq -e --arg image "$image" '.status == "exact_match" and .public_data_used == false
    and .fixture_semantic_sha256 == "6f6ed424b40eeb0894fe0ba6f2a38d27038941aca1966c1528627a28fc2e827b"
    and .baseline.verified_stage_outputs == 28 and .native.verified_stage_outputs == 29
    and .native.image_id == $image
    and .native.extension_sha256 == "62cf9a5349df0c725a18a3a8afb0d284a5d280e0004b8b27d754ae2780f473a8"' \
    "$preflight/synthetic_comparison.json" >/dev/null
stamp 'synthetic preflight passed: exact numerical comparison with archived baseline'

phase=public_fixed_three
stamp "phase=$phase"
bash "$ops/run_review_v2_monitored.sh" "$work" "$repo" "$run" "$observations" "$image" \
    "$dataset/raw_paper_verified" "$dataset/archives"
phase=finished
