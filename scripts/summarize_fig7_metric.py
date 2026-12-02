"""Summarize the once-only Fig. 7 unit diagnostic from archived files, without rerunning it."""
import argparse
import hashlib
import json
from pathlib import Path


UNITS = {"ms": .001, "s": .000001, "us": 1.0}
STAGES = ("input", "frontend", "colmap_execute", "colmap_validate", "frequency",
          "geometry", "optimization", "scene_report")
SCENE = "hubble-diagonal-fast"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for block in iter(lambda: fp.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def canonical(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def read(path, hashes, label):
    if not path.is_file():
        return None
    blob = path.read_bytes()
    hashes[label] = hashlib.sha256(blob).hexdigest()
    return json.loads(blob)


def last_completed_checkpoint(arm, hashes):
    last = None
    for index, name in enumerate(STAGES, 1):
        path = arm / "backend/stages" / f"{index:02d}_{name}.stage.json"
        checkpoint = read(path, hashes, f"checkpoint_{index:02d}_{name}")
        if checkpoint is None:
            break
        record = checkpoint["record"]
        require(record["stage"] == name and checkpoint["record_sha256"] == canonical(record),
                f"{arm.name}: corrupt {name} stage checkpoint")
        if record["status"] == "failed":
            break
        require(record["status"] == "completed", f"{arm.name}: invalid checkpoint status")
        last = name
    return last


def summarize(root):
    meta = {}
    pre = read(root / "preflight.json", meta, "preflight")
    finish = read(root / "finished.json", meta, "finished")
    authority = read(root / "authority.json", meta, "authority")
    # A failed gate may have created an empty stdout file before exiting.
    dbfile = root / "control_db.json"
    if dbfile.is_file() and not dbfile.stat().st_size:
        meta["control_db"] = digest(dbfile)
        dbcontrol = None
    else:
        dbcontrol = read(dbfile, meta, "control_db")
    arms = {}
    shared = {}
    for unit, scale in UNITS.items():
        arm = root / unit
        hashes = {}
        attempt = read(arm / "attempt.json", hashes, "attempt")
        resource = read(arm / "resource.json", hashes, "resource")
        front = read(arm / "frontend/summary.json", hashes, "frontend_summary")
        back = read(arm / "backend/backend_summary.json", hashes, "backend_summary")
        active = read(arm / "backend/active_stage.json", hashes, "active_stage")
        last_checkpoint = last_completed_checkpoint(arm, hashes)
        record = {"status": "not_attempted" if attempt is None else "no_terminal_resource_receipt",
                  "elapsed_s": None, "resource_or_execution_issue": None, "container_removed": None,
                  "last_recorded_backend_active_stage": active["stage"] if active is not None else None,
                  "last_completed_backend_stage_checkpoint": last_checkpoint,
                  "frontend": None, "backend": None, "sha256": hashes}
        arms[unit] = record
        prelaunch = resource is not None and resource["censor_or_error"] == "prelaunch_disk_guard"
        if attempt is not None:
            require(not prelaunch and pre is not None and attempt["unit"] == unit and attempt["image"] == pre["image"],
                    f"{unit}: unbound image or unit")
        else:
            require((resource is None or (prelaunch and resource["container"] is None
                                         and resource["removed"] is None and resource["exit_code"] is None))
                    and front is None and back is None and active is None and last_checkpoint is None,
                    f"{unit}: evidence has no attempt record")
        if resource is not None:
            cause = resource["censor_or_error"]
            record.update(elapsed_s=resource["elapsed_s"], container_removed=resource["removed"],
                          resource_or_execution_issue=cause, exit_code=resource["exit_code"],
                          oom=resource["oom"],
                          status=("resource_censored" if prelaunch or cause in ("wall_limit", "disk_guard", "oom")
                                  else "execution_error" if cause is not None else "method_terminal"))
            require(cause is not None or (resource["exit_code"] == 0 and back is not None),
                    f"{unit}: missing terminal backend result")
        if front is not None:
            require(front["schema"] == "esfo-fig7-metric-frontend-v1" and front["whole_sequence"] is True
                    and front["scene"] == SCENE and front["unit"] == unit
                    and front["metric_units_per_us"] == scale and front["window_width_ms"] == 30,
                    f"{unit}: wrong frontend condition")
            for name in ("raw_eq4_observations", "views", "window_support", "track_ages"):
                p = arm / "frontend" / (name + ".npz")
                expected = front["artifacts"][name]
                require(p.stat().st_size == expected["size_bytes"] and digest(p) == expected["sha256"],
                        f"{unit}: frontend {name} differs")
                hashes[name] = expected["sha256"]
            keep = ("event_count", "duration_us", "window_width_ms", "logical_window_count", "corner_count",
                    "corner_mask_sha256", "density_kept_corner_count", "hdbscan_noise_count", "cluster_count",
                    "track_count", "observation_count", "events_in_eq4_observations", "windows_reduced",
                    "max_reduction", "before_track_merge_hdbscan_clusters", "after_track_merge_observations",
                    "expected_positive_raw_pairs", "expected_raw_correspondence_rows",
                    "archived_ms_arrays_exact", "input_identity_sha256")
            f = {key: front[key] for key in keep}
            f["hdbscan_non_noise_corner_count"] = front["density_kept_corner_count"] - front["hdbscan_noise_count"]
            require(f["hdbscan_non_noise_corner_count"] >= 0, f"{unit}: noise exceeds filtered count")
            shared[unit] = tuple(front[k] for k in ("event_count", "duration_us", "input_identity_sha256",
                                                    "logical_window_count", "corner_count", "corner_mask_sha256"))
            record["frontend"] = f
        if back is None:
            continue
        require(front is not None and back["schema"] == "esfo-fig7-metric-backend-v1" and back["scene"] == SCENE,
                f"{unit}: backend not bound to scene")
        ident = back["frontend_identity"]
        require(ident["unit"] == unit and ident["metric_units_per_us"] == scale
                and ident["summary_sha256"] == canonical(front) and ident["views_sha256"] == hashes["views"]
                and ident["input_identity_sha256"] == front["input_identity_sha256"],
                f"{unit}: frontend/backend binding mismatch")
        scene = read(arm / "backend/scene_result.json", hashes, "scene_result")
        require(scene is not None and hashes["scene_result"] == back["scene_result_sha256"]
                and scene["scene"] == SCENE and back["status"] == scene["status"]
                and back["first_failure"] == scene["first_failure"], f"{unit}: scene result mismatch")
        st = [{"stage": x["stage"], "status": x["status"]} for x in scene["stages"]]
        require(st == back["stages"], f"{unit}: inconsistent terminal stages")
        complete = back["status"] == "completed"
        require(back["status"] in ("failed", "completed") and back["orbit_accepted"] is complete
                and (complete == (back["first_failure"] is None)), f"{unit}: ambiguous reconstruction")
        if complete:
            require([x["stage"] for x in st] == list(STAGES) and all(x["status"] == "completed" for x in st)
                    and scene["diagnostics"]["optimization"]["status"] == "available"
                    and back["registered_model"]["status"] == "available"
                    and back["registered_model"]["value"]["registered_window_count"] > 0
                    and back["registered_model"]["value"]["reconstructed_point_count"] > 0,
                    f"{unit}: no physical evidence for accepted orbit")
        stats = back["pair_stats"]
        limit = back["pair_stats_limitation"]
        require(stats is not None or limit is not None, f"{unit}: missing pair evidence labeled complete")
        require(back["expected_raw_correspondence_rows_from_track_membership"] ==
                front["expected_raw_correspondence_rows"], f"{unit}: raw row expectations differ")
        if limit is None:
            require(stats["raw"]["positive_pairs"] == front["expected_positive_raw_pairs"]
                    and stats["raw"]["total_rows"] == front["expected_raw_correspondence_rows"],
                    f"{unit}: measured DB differs from frontend expected raw matches")
        record["backend"] = {k: back[k] for k in ("status", "first_failure", "frontend_support_limit",
                             "expected_raw_correspondence_rows_from_track_membership", "registered_model",
                             "pair_stats_limitation", "stages")}
        record["backend"].update(
            # A partial database is not an observed final count.
            complete_pair_stats=stats if limit is None else None,
            partial_pair_stats=stats if limit is not None else None,
            accepted_orbit=(complete if record["status"] == "method_terminal" else None))
    control = shared.get("ms")
    equal = all(x == control for x in shared.values()) if control is not None and len(shared) > 1 else None
    require(equal is not False, "input, physical timeline or eFAST detections differ between completed frontends")
    if finish is not None:
        require(authority is not None and dbcontrol is not None and dbcontrol["database_content_equal"] is True
                and dbcontrol["ms_raw_importer_bytes_equal"] is True, "missing terminal authority or ms DB gate")
        require(all(v["status"] in ("method_terminal", "execution_error", "resource_censored")
                    and (v["container_removed"] is True or v["resource_or_execution_issue"] == "prelaunch_disk_guard")
                    for v in arms.values())
                and finish["remaining_study_containers"] == 0, "incomplete terminal cleanup evidence")
    return {"schema": "esfo-fig7-metric-comparison-v1", "scene": SCENE, "preflight": pre,
            "finished": finish, "metadata_sha256": meta, "conditions": arms,
            "frontends_compared": list(shared), "identical_recording_timeline_and_efast_vs_ms": equal,
            "scope": "Single, previously observed recording; joint metric scale sensitivity only. "
                     "No ground-truth accuracy or recommendation of a replacement reference unit."}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    if not args.root.is_dir():
        p.error("study root does not exist")
    try:
        print(json.dumps(summarize(args.root), indent=2, sort_keys=True, allow_nan=False))
    except (OSError, KeyError, ValueError, TypeError) as error:
        p.exit(1, f"Fig. 7 metric evidence rejected: {error}\n")


if __name__ == "__main__":
    main()
