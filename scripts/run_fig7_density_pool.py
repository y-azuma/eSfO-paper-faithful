"""One-scene, one-change Eq. (2) sensitivity study, not a reference rerun.

Execute in the exact bounded Linux reference-metric image, with a read-only,
separately hash-recorded copy of this driver, public input and old control.
No CLI flags for tuning; the output directory must not already exist.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np

from esfo import metric_scale_frontend as measure
from esfo import topspin_worker as worker
from esfo.colmap import build_undistorted_views, expected_raw_correspondence_count
from esfo.config import REFERENCE_FRONTEND, reference_mismatches
from esfo.experimental import run_frontend_raw_sensitivity
from esfo.metric_scale_backend import _db_counts
from esfo.pipeline import StageExecution
from esfo.provenance import atomic_write_json, canonical_hash, file_sha256
from esfo.topspin_input import inspect_topspin_scene, load_topspin_scene
from esfo.topspin_supervisor import assert_topspin_container_memory_limit


IMAGE = "sha256:6d9c5c449d944d4896706ae241680183e08ba04536c36b3004f8e014c898ff60"
FRONT_SCHEMA = "esfo-fig7-density-pool-frontend-v1"
BACK_SCHEMA = "esfo-fig7-density-pool-backend-v1"
EXPERIMENT = "eq2_density_neighbor_population"
CONTROL_FILES = {
    "ms/frontend/summary.json": "99d44474f22d750f5118b8627e268d6dc4115769295f1c28f50105d94c16e774",
    "ms/backend/backend_summary.json": "ebad67a55357b726f40be0ee3b45c9bc2fce50d1ae4d2cd0c5c94d37020e64b1",
    "control_db.json": "1484c86da91257967290d5e2a6cda8f249032b1ad59c12ffd9f62547bac414ba",
}


def read_control(root):
    for name, sha in CONTROL_FILES.items():
        if file_sha256(root / name) != sha:
            raise ValueError(f"frozen control evidence differs: {name}")
    front, back, db = (json.loads((root / name).read_text()) for name in CONTROL_FILES)
    for key, info in front["artifacts"].items():
        if file_sha256(root / "ms/frontend" / (key + ".npz")) != info["sha256"]:
            raise ValueError(f"control frontend artifact differs: {key}")
    work = root / "ms/backend/work/03_colmap_execute"
    for name, key in (("database.db", "ms_database_sha256"), ("all_pairs.txt", "ms_all_pairs_sha256")):
        if file_sha256(work / name) != db[key]:
            raise ValueError(f"control COLMAP artifact differs: {name}")
    return front, back


def polarity_scores(density, polarities):
    """Diagnostic only, computed from the engine output, not a new gate."""
    labels = polarities[density.corner_indices]
    report = {}
    for polarity in (0, 1):
        select = labels == polarity
        scores = density.scores[select]
        thresholds = density.thresholds[select]
        if scores.size and not (np.all(thresholds == thresholds[0]) and
                                np.all(density.keep[select] == (scores >= thresholds))):
            raise ValueError("polarity threshold/decision inconsistent with Eq. (2)")
        report[str(polarity)] = {
            "candidate_count": int(scores.size), "kept_count": int(density.keep[select].sum()),
            "computed_score_mean": float(scores.mean()) if scores.size else None,
            "threshold_used": float(thresholds[0]) if scores.size else None,
            "score_percentiles": dict(zip(("p0","p25","p50","p75","p95","p100"),
                                           np.percentile(scores, [0,25,50,75,95,100]).tolist(),
                                           strict=True)) if scores.size else None,
        }
    return report


def make_frontend(events, calib, output, identity, control, *, scene_name=measure.SCENE):
    cfg = replace(REFERENCE_FRONTEND, density_neighbors="corner_events")
    changes = [k for k, val in cfg.as_dict().items() if val != REFERENCE_FRONTEND.as_dict()[k]]
    if changes != ["density_neighbors"] or REFERENCE_FRONTEND.density_neighbors != "raw_events":
        raise ValueError("expected exactly one change to reference")
    out = run_frontend_raw_sensitivity(events, cfg)
    if out.reference_mismatches != tuple(reference_mismatches(cfg)):
        raise ValueError("unbound variant configuration")
    r = out.result
    raw_duration = int(events.t_us[-1]) - int(events.t_us[0])
    n = math.floor((raw_duration / 1000.) / cfg.track_window_ms) - 1
    mask_sha = hashlib.sha256(memoryview(r.corner_mask)).hexdigest()
    invariant = dict(event_count=len(events), duration_us=raw_duration, logical_window_count=n,
                     corner_count=int(np.count_nonzero(r.corner_mask)), corner_mask_sha256=mask_sha,
                     window_width_ms=cfg.track_window_ms, input_identity_sha256=identity)
    for k, v in invariant.items():
        if control[k] != v:
            raise ValueError(f"control invariant differs: {k}")
    views = build_undistorted_views(r.observations, max_window_index=n, calibration=calib)
    output.mkdir(exist_ok=False)
    worker._write_views(output / "views.npz", views)
    worker._write_raw_eq4_observations(output / "raw_eq4_observations.npz", r.observations)
    measure._write_physical_track_ages(output / "track_ages.npz", r, events)
    pairs, rows = measure._expected_raw_counts(views)
    before, after = measure._window_support(events, r, n)
    np.savez(output / "window_support.npz", window_index=np.arange(1, n+1),
             clusters_before_merge=before, observations_after_merge=after)
    info = {p.stem: {"sha256": file_sha256(p), "size_bytes": p.stat().st_size}
            for p in sorted(output.glob("*.npz"))}
    report = dict(
        schema=FRONT_SCHEMA, evidence_class="experimental_diagnostic",
        experiment=EXPERIMENT, density_neighbors="corner_events",
        reference_mismatches=list(out.reference_mismatches), frontend_config=cfg.as_dict(),
        archived_ms_arrays_exact=None, scene=scene_name, unit="ms", whole_sequence=True,
        metric_units_per_us=cfg.timestamp_scale_us_to_ms, **invariant,
        density_kept_corner_count=int(r.density.kept_indices.size),
        density_score_by_polarity=polarity_scores(r.density, events.p),
        hdbscan_noise_count=int(r.clustering.metadata["noise_count"]),
        cluster_count=len(r.clustering.clusters), track_count=len(r.association.tracks),
        observation_count=len(r.observations), expected_positive_raw_pairs=pairs,
        expected_raw_correspondence_rows=rows,
        events_in_eq4_observations=sum(o.event_count for o in r.observations),
        before_track_merge_hdbscan_clusters=measure._support_stats(before),
        after_track_merge_observations=measure._support_stats(after),
        windows_reduced=int(np.count_nonzero(before != after)),
        max_reduction=int((before-after).max()), artifacts=info)
    atomic_write_json(output / "summary.json", report)
    return report


def bind_pool(frontend, scene):
    """Bind this diagnostic only; the old metric adapter must not accept it."""
    summary = json.loads((frontend / "summary.json").read_text())
    cfg = replace(REFERENCE_FRONTEND, density_neighbors="corner_events")
    identity = {"experiment": EXPERIMENT, "frontend_schema": FRONT_SCHEMA,
                "density_neighbors": "corner_events", "reference_mismatches": reference_mismatches(cfg),
                "frontend_config_sha256": canonical_hash(cfg.as_dict()), "driver_sha256": file_sha256(__file__),
                "unit": "ms", "metric_units_per_us": cfg.timestamp_scale_us_to_ms,
                "input_identity_sha256": canonical_hash(scene.input_identity)}
    required = dict(schema=FRONT_SCHEMA, experiment=EXPERIMENT, density_neighbors="corner_events",
                    reference_mismatches=identity["reference_mismatches"], frontend_config=cfg.as_dict(),
                    scene=scene.scene_name, unit="ms", metric_units_per_us=cfg.timestamp_scale_us_to_ms,
                    input_identity_sha256=identity["input_identity_sha256"], whole_sequence=True,
                    evidence_class="experimental_diagnostic")
    if any(summary.get(k) != val for k, val in required.items()):
        raise ValueError("density-pool condition or audited scene does not match frontend")
    path = frontend / "views.npz"
    sha = summary["artifacts"]["views"]["sha256"]
    if file_sha256(path) != sha:
        raise ValueError("density-pool view hash mismatch")
    views = worker._read_views(path)
    rows = expected_raw_correspondence_count(views)
    if (len(views) != summary["logical_window_count"] or
            sum(len(v.track_ids) for v in views) != summary["observation_count"] or
            rows != summary["expected_raw_correspondence_rows"]):
        raise ValueError("density-pool counts inconsistent with views")
    identity.update(summary_sha256=canonical_hash(summary), views_sha256=sha)
    def load(directory):
        copied = directory / "views.npz"
        shutil.copyfile(path, copied)
        if file_sha256(copied) != sha:
            raise ValueError("density-pool views changed during handoff")
        report = directory / "frontend.json"
        atomic_write_json(report, summary)
        return StageExecution({"frontend": report, "views": copied}, identity)
    return load, identity, rows, summary["observation_count"]


def run_pool_backend(scene, frontend, output, *, code, dependencies, colmap_executable):
    load, identity, expected_rows, n_obs = bind_pool(frontend, scene)
    output.mkdir(exist_ok=False)
    # The old image's generic stage runner uses a legacy name for *all* external
    # adapters. Its stage fingerprints include our explicit external identity;
    # its raw receipt is retained unedited, not relabelled as a reference run.
    worker._run_topspin_stages(scene, output, code_identity=code, dependencies=dependencies,
                               colmap_executable=colmap_executable, diagnostic_frontend=load,
                               diagnostic_identity=identity)
    scene_path = output / "scene_result.json"
    result = json.loads(scene_path.read_text())
    if not result["stages"] or any(s["config"].get("external_frontend") != identity
                                   for s in result["stages"]):
        raise ValueError("stage fingerprints not bound to density-pool identity")
    work = output / "work/03_colmap_execute"
    counts, limitation = None, "no_confirmed_completed_matches_import"
    if (work / "logs/03_mapper.stderr.txt").is_file():
        counts = _db_counts(work / "database.db")
        limitation = ("imported_pairs_or_verification_incomplete"
                      if counts["raw"]["total_rows"] != expected_rows or
                      counts["raw_pairs_missing_geometry_record"] or counts["unexpected_geometry_pairs"]
                      else None)
    report = dict(
        schema=BACK_SCHEMA, experiment=EXPERIMENT, scene=scene.scene_name, frontend_identity=identity,
        status=result["status"], first_failure=result["first_failure"],
        frontend_support_limit=("no_eq4_observations" if n_obs == 0 else
                                "no_shared_tracks_across_views" if expected_rows == 0 else None),
        expected_raw_correspondence_rows_from_track_membership=expected_rows,
        pair_stats=counts, pair_stats_limitation=limitation, orbit_accepted=result["status"] == "completed",
        registered_model=result["diagnostics"]["colmap"],
        stages=[{"stage": s["stage"], "status": s["status"], "fingerprint": s["fingerprint"]}
                for s in result["stages"]],
        underlying_stage_runner_schema=result["schema"], scene_result_sha256=file_sha256(scene_path),
        code=dict(code), dependencies=dict(dependencies))
    atomic_write_json(output / "backend_summary.json", report)
    return report


def self_test():
    """No public inputs/mounts. Oracle in integer us/px, independent of KDTree."""
    from esfo.audit_fixtures import build_efast_oracle_events
    from esfo.colmap import Calibration, iter_pair_matches
    from esfo.data import EventSequence
    from esfo.frontend import _density_filter_unchecked
    from esfo.metric_scale_backend import _bind as old_bind
    from esfo.topspin_input import VerifiedTopspinScene
    import runpy
    require = np.testing.assert_equal
    # Four edge cases: counting the query; same xy at exactly 7ms;
    # spatial distance exactly 7; just outside in time. Noncorner events
    # have same position/polarity as queries; asymmetric polarities have
    # different actual score means, so a global-mean implementation fails.
    records = [(0,10,0,1),(0,17,0,1),(0,32,0,1),(0,17,0,0),(0,17,0,0),
               (0,10,1,1),(0,17,1,1),(0,32,1,1),(0,17,1,1),(0,10,1,0),
               (7000,10,0,1),(7000,10,1,1),(7001,10,0,1),(7001,10,1,0)]
    t,x,p,is_corner = np.array(records, dtype=np.int64).T
    e = EventSequence.from_arrays(t, x, np.zeros_like(x), p, width=40, height=16)
    ids = np.flatnonzero(is_corner)
    actual = _density_filter_unchecked(e.to_relative_ms(), ids,
                                      replace(REFERENCE_FRONTEND, density_neighbors="corner_events"))
    counts = [sum(int(p[i] == p[j] and (t[i]-t[j])**2 + (1000*(x[i]-x[j]))**2 <= 7000**2)
                  for j in ids) for i in ids]
    s = np.array(counts, dtype=np.float64)/7.
    threshold = np.array([s[p[ids] == p[i]].mean() for i in ids])
    require(actual.scores, s); require(actual.thresholds, threshold)
    require(actual.keep, s >= threshold); require(actual.kept_indices, ids[s >= threshold])
    if len(set(threshold.tolist())) != 2:
        raise AssertionError("fixture does not separate the polarity means")
    # Handoff and negative schema test using a second fixture which really
    # runs eFAST/HDBSCAN/Eq.3-4 (not constructed 2D views).
    arrays = build_efast_oracle_events()
    events = EventSequence.from_arrays(*arrays, width=240, height=180)
    cal = Calibration(220,200,120,90,.12,-.01,.002,-.001,.001)
    executed_fixed_backend = False
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        npz = root / "events.npz"
        np.savez(npz, t=events.t_us.astype(np.int64), x=events.x.astype(np.int16),
                 y=events.y.astype(np.int16), p=events.p.astype(np.uint8))
        fixture_identity = {"synthetic":"efast-oracle", "converted_files":{"events.npz":{
            "sha256":file_sha256(npz), "size_bytes":npz.stat().st_size}}}
        scene = VerifiedTopspinScene("synthetic-oracle", events.width, events.height, cal,
                                     len(events), npz, json.dumps(fixture_identity))
        ident = canonical_hash(scene.input_identity)
        front = root / "frontend"
        control = measure.evaluate_frontend(events, cal, "ms", root / "control")
        control.update(input_identity_sha256=ident, scene=scene.scene_name)
        atomic_write_json(root / "control/summary.json", control)
        candidate = make_frontend(events, cal, front, ident, control, scene_name=scene.scene_name)
        require(candidate["corner_mask_sha256"], control["corner_mask_sha256"])
        require(candidate["corner_count"], 1000)
        if candidate["density_kept_corner_count"] == control["density_kept_corner_count"]:
            raise AssertionError("integration fixture does not discriminate the pool")
        for fn in (lambda: old_bind(front, scene),
                   lambda: bind_pool(root / "control", scene)):
            try:
                fn()
            except ValueError:
                pass
            else:
                raise AssertionError("old/new adapter did not reject opposite schema")
        old_bind(root / "control", scene)  # valid original synthetic wire format
        (root / "backend").mkdir()
        atomic_write_json(root / "backend/backend_summary.json", {"schema": BACK_SCHEMA})
        original_check = runpy.run_path(str(Path(worker.__file__).resolve().parents[1] /
                                            "scripts/check_fig7_metric_control.py"))["check"]
        try:
            original_check(root)
        except ValueError as exc:
            if not str(exc).startswith("frontend.schema:"):
                raise
        else:
            raise AssertionError("raw control checker accepted the density-pool arm")
        load, identity, rows, observations = bind_pool(front, scene)
        stage = root / "stage"
        stage.mkdir()
        payload = load(stage)
        require(dict(payload.diagnostics), identity)
        require(identity["density_neighbors"], "corner_events")
        require(identity["driver_sha256"], file_sha256(__file__))
        require(identity["reference_mismatches"], reference_mismatches(
                replace(REFERENCE_FRONTEND, density_neighbors="corner_events")))
        v = worker._read_views(stage / "views.npz")
        pairs = list(iter_pair_matches(v))
        require(rows, sum(len(pair.matches) for pair in pairs))
        require(observations, sum(len(view.track_ids) for view in v))
        require(len(pairs), candidate["expected_positive_raw_pairs"])
        if sys.platform == "linux":
            # The production preflight is run in this Linux image, with no public
            # inputs mounted; the Mac self-test does not claim binary equivalence.
            code, deps = worker._runtime_identity(IMAGE)
            be = run_pool_backend(scene, front, root / "backend_real", code=code,
                                  dependencies=deps, colmap_executable=worker._COLMAP_EXECUTABLE)
            require(be["schema"], BACK_SCHEMA)
            require(be["frontend_identity"], identity)
            if not all(any(s["stage"] == name and s["status"] == "completed" for s in be["stages"])
                       for name in ("input", "frontend")):
                raise AssertionError("synthetic input / non-reference frontend handoff failed")
            if not (root / "backend_real/work/03_colmap_execute/logs/01_database_creator.stderr.txt").is_file():
                raise AssertionError("fixed real COLMAP not invoked on synthetic scene")
            executed_fixed_backend = True
    print(json.dumps(dict(status="passed", public_data_used=False, schema=FRONT_SCHEMA,
                          driver_sha256=file_sha256(__file__), fixture_events=len(events),
                          exact_brute_force_corner_counts=counts, checked_polarities=[0,1],
                          crossover_rejected=True, backend_stage_handoff_executed=True,
                          fixed_linux_colmap_stage_executed=executed_fixed_backend)))


def main():
    if sys.argv[1:] == ["--self-test"]:
        self_test()
        return
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("raw-root", "archive-root", "control-root", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--image-id", required=True, choices=[IMAGE])
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    assert_topspin_container_memory_limit()
    baseline, original_back = read_control(args.control_root)
    code, deps = worker._runtime_identity(args.image_id)
    if original_back["code"] != code or original_back["dependencies"] != deps:
        raise ValueError("runtime or source differs from original control")
    scene = inspect_topspin_scene(args.raw_root, args.archive_root, measure.SCENE)
    ident = canonical_hash(scene.input_identity)
    if ident != baseline["input_identity_sha256"]:
        raise ValueError("audited recording differs from original control")
    args.output.mkdir(exist_ok=False)
    atomic_write_json(args.output / "start.json", dict(
        experiment="eq2_density_neighbor_population", experimental_only=True,
        control_source="archived, not rerun", control_receipts=CONTROL_FILES,
        base_image_id=IMAGE, driver_sha256=file_sha256(__file__), scene=measure.SCENE,
        input_identity_sha256=ident, engine_code=code, dependencies=deps,
        changed={"density_neighbors": {"from":"raw_events", "to":"corner_events"}}))
    frontdir = args.output / "frontend"
    front = make_frontend(load_topspin_scene(scene), scene.calibration, frontdir, ident, baseline)
    back = run_pool_backend(scene, frontdir, args.output / "backend", code=code, dependencies=deps,
                            colmap_executable=worker._COLMAP_EXECUTABLE)
    counts = back["pair_stats"]
    usable = counts is not None and back["pair_stats_limitation"] is None
    if usable and (counts["raw"]["total_rows"] != front["expected_raw_correspondence_rows"] or
                   counts["raw"]["positive_pairs"] != front["expected_positive_raw_pairs"]):
        raise ValueError("actual imported raw correspondence counts do not match frontend")
    atomic_write_json(args.output / "comparison.json", dict(
        schema="esfo-fig7-density-pool-comparison-v1", control_is_archived=True,
        scene=measure.SCENE, driver_sha256=file_sha256(__file__), input_identity_sha256=ident,
        raw_events={"frontend":baseline, "backend":original_back},
        corner_events={"frontend":front, "backend":back}, usable_candidate_pair_counts=usable))


if __name__ == "__main__":
    main()
