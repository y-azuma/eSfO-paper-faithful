#!/usr/bin/env bash
# Run the independently authorized, fixed three-scene review once; no retries.
# Run this wrapper inside a detached screen. All monitor output is outside the run root.
set -euo pipefail
umask 077
export LC_ALL=C PYTHONNOUSERSITE=1
unset PYTHONHOME

die() { printf 'TOPSPIN review-v2: %s\n' "$*" >&2; exit 1; }
[[ $# == 7 ]] || die 'usage: WORKTREE REPO_V1 NEW_RUN_ROOT OBSERVATION_DIR IMAGE_ID RAW_ROOT ARCHIVE_ROOT'
[[ $(uname -s) == Linux ]] || die 'requires the Linux 4070PC'
for tool in docker jq git realpath sha256sum timeout; do
    command -v "$tool" >/dev/null || die "missing command: $tool"
done

check_absolute_path() {
    [[ "$1" == /* && "$1" != / && "$1" != *','* && "$1" != *$'\n'* && "$1" != *$'\r'* ]] \
        || die 'paths must be absolute without commas or control line breaks'
}
existing_dir() {
    check_absolute_path "$1"
    [[ -d "$1" && $(realpath -e -- "$1") == "$1" ]] || die "not a canonical directory: $1"
}
fresh_dir() {
    check_absolute_path "$1"
    [[ ! -e "$1" && ! -L "$1" && -d "${1%/*}" && $(realpath -m -- "$1") == "$1" ]] \
        || die "needs an absent canonical directory with an existing parent: $1"
}
regular() { [[ -f "$1" && ! -L "$1" && $(realpath -e -- "$1") == "$1" ]]; }
overlap() { [[ "$1" == "$2" || "$1/" == "$2/"* || "$2/" == "$1/"* ]]; }
digest() { sha256sum < "$1" | cut -d ' ' -f 1; }

worktree=$1 repo_v1=$2 run_root=$3 observation=$4 image=$5 raw_root=$6 archive_root=$7
old_root=$repo_v1/runs/topspin/review-v1
old_report=$worktree/artifacts/gate_e/original_review_terminal_20261201.json
script_dir=$(realpath -e -- "$(dirname -- "${BASH_SOURCE[0]}")")
comparator=$script_dir/compare_review_v2.py
scenes=(camera-diagonal-slow hubble-perpendicular-med tdrs-sideon-fast)
scene_order='["camera-diagonal-slow","hubble-perpendicular-med","tdrs-sideon-fast"]'
docker_cmd=(docker --host unix:///var/run/docker.sock)
memory_limit=27917287424 # 26 GiB, as in the authorized launcher.

for directory in "$worktree" "$repo_v1" "$old_root" "$raw_root" "$archive_root"; do existing_dir "$directory"; done
[[ "$run_root" == "$repo_v1/runs/topspin/review-v2-accelerated" && \
   "$observation" == "$repo_v1/runs/topspin/review-v2-monitor" ]] || die 'only the two designated version-2 directories may be created'
fresh_dir "$run_root"
fresh_dir "$observation"
[[ "$worktree" != "$repo_v1" && $(git -C "$worktree" rev-parse --show-toplevel) == "$worktree" ]] \
    || die 'WORKTREE must be the separate authorized v2 checkout'
for destination in "$run_root" "$observation"; do
    for protected_path in "$worktree" "$old_root" "$raw_root" "$archive_root"; do
        if overlap "$destination" "$protected_path"; then die 'an output and protected path overlap'; fi
    done
done
if overlap "$raw_root" "$archive_root"; then die 'input directories overlap'; fi
[[ "$image" =~ ^sha256:[0-9a-f]{64}$ ]] || die 'expected a full immutable Docker image ID'
for path in "$old_report" "$old_root/ledger.json" "$old_root/summary.json" "$comparator" "$raw_root/acquisition_audit.json"; do
    regular "$path" || die "missing, modified layout, or symlinked report/input: $path"
done

source_digest=$(digest "$raw_root/acquisition_audit.json")
jq -e --arg raw "$raw_root" --arg archives "$archive_root" --arg input_sha "$source_digest" \
    '.scope == "review" and .raw_root == $raw and .archive_root == $archives and .input_audit.sha256 == $input_sha' \
    "$old_root/ledger.json" >/dev/null || die 'review input directories or acquisition audit differ from v1'

terminal_shape() {
    jq -e --argjson order "$scene_order" '
        .terminal == true and .scope == "review" and .scene_denominator == 3 and .scene_order == $order
        and (.scenes | keys) == ($order | sort) and (.status_counts.pending == 0 and .status_counts.running == 0)
        and ((.status_counts.completed + .status_counts.failed) == 3)
        and all(.scenes[]; .status == "completed" or .status == "failed")
    ' "$1" >/dev/null
}
old_ledger_sha=$(digest "$old_root/ledger.json")
old_summary_sha=$(digest "$old_root/summary.json")
old_report_sha=$(digest "$old_report")
terminal_shape "$old_root/summary.json" && terminal_shape "$old_report" && \
    jq -e --arg ledger "$old_ledger_sha" --arg summary "$old_summary_sha" \
        '.ledger.sha256 == $ledger and .summary.sha256 == $summary' "$old_report" >/dev/null \
    || die 'original terminal ledger/summary do not match the committed verified report'

python=$worktree/.venv/bin/python
[[ -x "$python" ]] || python=$repo_v1/.venv/bin/python
[[ -x "$python" ]] || die 'no existing eSfO Python environment found'
cd -- "$worktree"
export PYTHONPATH="$worktree"
revision=$(git rev-parse HEAD)
"$python" -B -c '
from pathlib import Path
import sys
from scripts.run_topspin import _check_authorizations, _clean_identity, _verify_image
root = Path.cwd()
identity = _clean_identity(root)
_check_authorizations(root, "review", identity, None)
_verify_image(sys.argv[1], identity)
' "$image" || die 'committed authorization, clean revision, or installed image verification failed'

mkdir -m 700 -- "$observation"

launcher_rc=null reporter_rc=null comparison_rc=null launcher_pid=null comparison_verdict=''
reason=monitor_start_failed outcome=failed reporter_removed=null
atomic_json() {
    local filename=$1
    shift
    jq -n "$@" > "$observation/$filename.tmp" && mv -- "$observation/$filename.tmp" "$observation/$filename"
}
finish() {
    local monitor_rc=$?
    # The monitor never signals, removes, or retries the launcher or scene containers.
    if ! atomic_json terminal_status.json --arg outcome "$outcome" --arg reason "$reason" \
        --arg now "$(date -Is)" --arg image "$image" --arg revision "$revision" \
        --argjson monitor_exit "$monitor_rc" --argjson launcher_exit "$launcher_rc" \
        --argjson launcher_pid "$launcher_pid" --argjson reporter_exit "$reporter_rc" \
        --argjson comparator_exit "$comparison_rc" --arg comparison_verdict "$comparison_verdict" \
        --argjson reporter_removed "$reporter_removed" \
        '{schema:"esfo-review-v2-monitor-v1",outcome:$outcome,reason:$reason,finished_at:$now,image_id:$image,
          revision:$revision,monitor_exit:$monitor_exit,launcher_exit:$launcher_exit,launcher_pid:$launcher_pid,
          reporter_exit:$reporter_exit,comparator_exit:$comparator_exit,reporter_removed:$reporter_removed,
          comparison_verdict:($comparison_verdict | select(length>0) // null)}'; then
        printf 'TOPSPIN review-v2: writing terminal monitor status failed\n' >&2
        exit 1
    fi
}
trap finish EXIT
trap 'reason=monitor_interrupted; exit 130' INT
trap 'reason=monitor_interrupted; exit 143' TERM

# Reserve the absent root atomically; leave it empty for the launcher's own lock.
mkdir -m 700 -- "$run_root" || die 'new review root could not be reserved'
reason=launcher_interrupted
"$python" -B -m scripts.run_topspin run --scope review --raw-root "$raw_root" \
    --archive-root "$archive_root" --run-root "$run_root" --image-id "$image" \
    > "$observation/launcher.stdout.log" 2> "$observation/launcher.stderr.log" &
launcher_pid=$!
atomic_json launcher_started.json --arg started "$(date -Is)" --arg image "$image" --arg revision "$revision" \
    --argjson pid "$launcher_pid" '{started_at:$started,image_id:$image,revision:$revision,launcher_pid:$pid}'

last_transition=''
poll_once() {
    local snapshot current stage=null cid label docker_state=null marker checkpoints last_checkpoint
    if regular "$run_root/summary.json"; then
        snapshot=$(jq -ce '{terminal,status_counts,scenes:(.scenes|map_values({status,
            failure_code:.first_failure.code,blocks_next_scene}))}' "$run_root/summary.json") || return 1
        for current in "${scenes[@]}"; do
            [[ $(jq -r --arg scene "$current" '.scenes[$scene].status' <<< "$snapshot") == running ]] || continue
            marker=$run_root/scenes/$current/worker/active_stage.json
            if regular "$marker"; then
                stage=$(jq -r '.stage // "unknown"' "$marker") || return 1
            fi
            marker=$run_root/scenes/$current/container_attempt.json
            if regular "$marker"; then
                cid=$(jq -r '.container_id // ""' "$marker") || return 1
                label=$(jq -r '.attempt_id // ""' "$marker") || return 1
                if [[ "$cid" =~ ^[0-9a-f]{64}$ && "$label" =~ ^[0-9a-f]{32}$ ]]; then
                    docker_state=$(timeout 10s "${docker_cmd[@]}" inspect --type container "$cid" 2>/dev/null | \
                        jq -ce --arg label "$label" --arg image "$image" '.[0] |
                            select(.Image==$image and .Config.Labels["org.esfo.topspin.attempt"]==$label) |
                            {status:.State.Status,oom_killed:.State.OOMKilled,restarts:.RestartCount}' \
                    ) || docker_state='{"status":"not_observed"}'
                fi
            fi
            checkpoints=$run_root/scenes/$current/worker/stages
            last_checkpoint=null
            for marker in "$checkpoints"/[0-9][0-9]_*.stage.json; do
                regular "$marker" || continue
                last_checkpoint=$(jq -c '.record | {stage,status}' "$marker") || return 1
            done
            snapshot=$(jq -c --arg scene "$current" --arg stage "$stage" --argjson docker_state "$docker_state" \
                --argjson checkpoint "$last_checkpoint" '. + {active_scene:$scene,active_stage:$stage,
                last_checkpoint:$checkpoint,active_container:$docker_state}' <<< "$snapshot") || return 1
            break
        done
    else
        snapshot='{"status":"waiting_for_ledger"}'
    fi
    if [[ "$snapshot" != "$last_transition" ]]; then
        jq -cn --arg at "$(date -Is)" --argjson snapshot "$snapshot" '{observed_at:$at} + $snapshot' \
            >> "$observation/transitions.jsonl" || return 1
        last_transition=$snapshot
    fi
}

while kill -0 "$launcher_pid" 2>/dev/null; do
    poll_once || printf '%s monitor snapshot unavailable; still waiting for launcher\n' "$(date -Is)" \
        >> "$observation/monitor.stderr.log"
    sleep 30
done
if wait "$launcher_pid"; then launcher_rc=0; else launcher_rc=$?; fi
atomic_json launcher_exit.json --arg finished "$(date -Is)" --argjson exit_code "$launcher_rc" \
    '{finished_at:$finished,exit_code:$exit_code}'
poll_once || printf '%s final monitor snapshot unavailable\n' "$(date -Is)" >> "$observation/monitor.stderr.log"

reason=terminal_scope_unverified
regular "$run_root/ledger.json" && regular "$run_root/summary.json" && terminal_shape "$run_root/summary.json" \
    || die 'the new review ledger did not reach three verified terminal attempts'
jq -e --arg image "$image" --arg revision "$revision" \
    '.image_id == $image and .code_identity.git_revision == $revision and .code_identity.git_dirty == false' \
    "$run_root/summary.json" >/dev/null || die 'terminal summary is not the launched review identity'

new_ledger_sha=$(digest "$run_root/ledger.json")
new_summary_sha=$(digest "$run_root/summary.json")
atomic_json original_file_hashes.json --arg old_ledger "$old_ledger_sha" --arg old_summary "$old_summary_sha" \
    --arg new_ledger "$new_ledger_sha" --arg new_summary "$new_summary_sha" \
    '{original_v1:{ledger_sha256:$old_ledger,summary_sha256:$old_summary},
      accelerated_v2:{ledger_sha256:$new_ledger,summary_sha256:$new_summary}}'

verify_owned_cleanup() {
    local root=$1 summary=$1/summary.json scene report cid owner label_matches id_matches image_id
    image_id=$(jq -er '.image_id' "$summary") || return 1
    local seen_ids=' ' seen_owners=' '
    for scene in "${scenes[@]}"; do
        report=$root/scenes/$scene/container_result.json
        regular "$report" && [[ $(digest "$report") == "$(jq -r --arg scene "$scene" '.scenes[$scene].container_report.sha256' "$summary")" ]] \
            || return 1
        jq -e --arg scene "$scene" '.scenes[$scene].blocks_next_scene == false' "$summary" >/dev/null || return 1
        jq -e --arg scene "$scene" --arg image "$image_id" '
            .schema == "esfo-topspin-container-attempt-v1" and .scene == $scene and .image_id == $image
            and .container_removed == true and (.attempt_id | test("^[0-9a-f]{32}$"))
            and (.container_id | test("^[0-9a-f]{64}$")) and (.name == ("esfo-topspin-" + .attempt_id))
        ' "$report" >/dev/null || return 1
        cid=$(jq -r '.container_id' "$report") && owner=$(jq -r '.attempt_id' "$report") || return 1
        [[ "$seen_ids" != *" $cid "* && "$seen_owners" != *" $owner "* ]] || return 1
        seen_ids+="$cid "; seen_owners+="$owner "
        label_matches=$(timeout 15s "${docker_cmd[@]}" ps --all --quiet --no-trunc \
            --filter "label=org.esfo.topspin.attempt=$owner") || return 1
        id_matches=$(timeout 15s "${docker_cmd[@]}" ps --all --quiet --no-trunc --filter "id=$cid") || return 1
        [[ -z "$label_matches" && -z "$id_matches" ]] || return 1
    done
}

reason=owned_scene_cleanup_unverified
verify_owned_cleanup "$old_root" && verify_owned_cleanup "$run_root" \
    || die 'an original or accelerated scene container cleanup could not be verified; no comparison'

# Use the producing image so OpenCV bitwise checks use the same native build.
# The review directory is bound read-only. A separate short-lived audit container
# owns no GPU, Docker socket or state. An internal timeout bounds the reporter.
reason=strict_report_failed
audit_owner="review-v2-$(date +%s%N)-$$"
if "${docker_cmd[@]}" run --rm --init --name "esfo-topspin-audit-$audit_owner" \
    --label "org.esfo.topspin.audit=$audit_owner" --pull=never --network=none --restart=no \
    --cgroupns=private --read-only --cap-drop=ALL --security-opt=no-new-privileges \
    --memory "$memory_limit" --memory-swap "$memory_limit" --user "$(id -u):$(id -g)" \
    --env HOME=/tmp --env PYTHONDONTWRITEBYTECODE=1 --tmpfs /tmp:rw,nosuid,nodev,mode=1777 \
    --workdir /opt/esfo --mount "type=bind,source=$run_root,target=/review,readonly,bind-propagation=rprivate,bind-recursive=readonly" \
    --entrypoint /usr/bin/timeout "$image" --signal=TERM --kill-after=30s 30m \
    /opt/esfo-python/bin/python3.10 -B -m scripts.report_topspin_review --run-root /review \
    > "$observation/verified_report.json.tmp" 2> "$observation/reporter.stderr.log"; then
    reporter_rc=0
else
    reporter_rc=$?
fi
reason=owned_reporter_cleanup_unverified
if reporter_left=$(timeout 15s "${docker_cmd[@]}" ps --all --quiet --no-trunc \
    --filter "label=org.esfo.topspin.audit=$audit_owner") && [[ -z "$reporter_left" ]]; then
    reporter_removed=true
else
    reporter_removed=false
    die 'cannot confirm the audit container is gone; no comparison'
fi

reason=strict_report_failed
[[ "$reporter_rc" == 0 ]] && terminal_shape "$observation/verified_report.json.tmp" && \
    jq -e --arg ledger "$new_ledger_sha" --arg summary "$new_summary_sha" \
        '.partial == false and .ledger.sha256 == $ledger and .summary.sha256 == $summary
         and all(.scenes[]; .container_cleanup_confirmed == true)' "$observation/verified_report.json.tmp" >/dev/null \
    || die 'strict reporter validation failed; no comparison'
mv -- "$observation/verified_report.json.tmp" "$observation/verified_report.json"
new_report_sha=$(digest "$observation/verified_report.json")

unchanged() {
    [[ $(digest "$old_root/ledger.json") == "$old_ledger_sha" && $(digest "$old_root/summary.json") == "$old_summary_sha" \
        && $(digest "$run_root/ledger.json") == "$new_ledger_sha" && $(digest "$run_root/summary.json") == "$new_summary_sha" \
        && $(digest "$old_report") == "$old_report_sha" \
        && $(digest "$observation/verified_report.json") == "$new_report_sha" ]]
}
reason=ledger_or_summary_changed
unchanged || die 'a source ledger or summary changed; no comparison'
reason=launcher_nonzero_exit
[[ "$launcher_rc" == 0 ]] || die "launcher exited $launcher_rc; no comparison"

reason=comparison_failed
if "$python" -B "$comparator" "$old_root" "$run_root" "$old_report" "$observation/verified_report.json" \
    > "$observation/comparison.json.tmp" 2> "$observation/comparison.stderr.log"; then
    comparison_rc=0
else
    comparison_rc=$?
fi
case "$comparison_rc" in
    0) expected_verdict=matched_compared_evidence; final_outcome=completed ;;
    1) expected_verdict=different; final_outcome=completed_with_comparison_difference ;;
    3) expected_verdict=inconclusive; final_outcome=completed_with_unavailable_comparisons ;;
    *) die "verified terminal comparison exited $comparison_rc" ;;
esac
jq -e --arg verdict "$expected_verdict" --argjson order "$scene_order" \
    --arg old_report "$old_report_sha" --arg new_report "$new_report_sha" \
    --arg old_ledger "$old_ledger_sha" --arg new_ledger "$new_ledger_sha" \
    --arg old_summary "$old_summary_sha" --arg new_summary "$new_summary_sha" '
      .schema == "esfo-topspin-cross-run-diagnostic-v1" and .status == $verdict
      and .scene_denominator == 3 and (.scenes | keys) == ($order | sort)
      and .runs.old.report.sha256 == $old_report and .runs.new.report.sha256 == $new_report
      and .runs.old.ledger.sha256 == $old_ledger and .runs.new.ledger.sha256 == $new_ledger
      and .runs.old.summary.sha256 == $old_summary and .runs.new.summary.sha256 == $new_summary
    ' "$observation/comparison.json.tmp" >/dev/null || die 'comparison did not bind the expected verdict and evidence hashes'
reason=ledger_or_summary_changed
unchanged || die 'a source ledger or summary changed during comparison'
reason=report_publication_failed
mv -- "$observation/comparison.json.tmp" "$observation/comparison.json"
atomic_json report_hashes.json --arg report "$new_report_sha" \
    --arg comparison "$(digest "$observation/comparison.json")" \
    '{verified_report_sha256:$report,comparison_sha256:$comparison}'
comparison_verdict=$expected_verdict
reason=terminal_evidence_verified outcome=$final_outcome
