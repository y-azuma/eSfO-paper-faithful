"""Locate matching-count losses in the archived v2 TOPSPIN run and D-016.

Read only; no detector/model invocation, mutable SQLite, or new thresholds.
Only path-free aggregate counts are emitted. Run with the archived NumPy env.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3

import numpy as np


SCENES = ("camera-diagonal-slow", "hubble-perpendicular-med", "tdrs-sideon-fast")
FIGURE7_SCENES = ("hubble-diagonal-fast",)
GATES = (15, 25, 50, 100)
WINDOW_MS = 30
MAX_IMAGE_ID = 2_147_483_647
WATERMARK = 7
LAG_EDGES = (1, 4, 16, 64, 256, 1024)
LAG_LABELS = ("1", "2-4", "5-16", "17-64", "65-256", "257-1024", "1025+")
REPORT_SHA = "376bd35235c6b439954c153cb7e55ea21e5094ee623adbd147ea3ead1fd732fb"
D016_SHA = "ca0af43467f4b99f767621459d93a52f435caf606f5d2aed8346066ca125e0f9"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def identity(path):
    require(path.is_file() and path.resolve(strict=True) == path, "not a regular archived file")
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        for data in iter(lambda: handle.read(1 << 20), b""):
            size += len(data)
            digest.update(data)
    return {"sha256": digest.hexdigest(), "size_bytes": size}


def bound(path, expected):
    current = identity(path)
    require(all(current[key] == expected[key] for key in current), "archived asset hash or size differs")
    return current


def packet(path, sha):
    require(identity(path)["sha256"] == sha, "archived JSON hash differs")
    return json.loads(path.read_text(encoding="utf8"))


def stage_asset(root, record, key, relative):
    declared = record["output_files"][key]
    require(declared["path"] == f"/output/{relative}", "unexpected stage output path")
    path = root / relative
    return path, bound(path, declared)


PERCENTILES = (0, 25, 50, 75, 90, 95, 100)


def quantiles(values):
    if len(values) == 0:
        return None
    return {f"p{p}": float(value) for p, value in zip(PERCENTILES, np.percentile(values, PERCENTILES))}


def histogram_quantiles(histogram):
    ordered = sorted((key, count) for key, count in histogram.items() if count > 0)
    if not ordered:
        return None
    keys, counts = zip(*ordered)
    cumulative = np.cumsum(counts)
    ranks = ((int(cumulative[-1]) - 1) * np.asarray(PERCENTILES, dtype=float)) / 100
    low, high = np.floor(ranks).astype(int), np.ceil(ranks).astype(int)
    keys = np.asarray(keys)
    lp = keys[np.searchsorted(cumulative, low, side="right")]
    hp = keys[np.searchsorted(cumulative, high, side="right")]
    values = lp + (hp - lp) * (ranks - low)
    return {f"p{p}": float(val) for p, val in zip(PERCENTILES, values)}


def longest_tracks(offsets, ids, age_ids, ages_ms, raw_eq4):
    require(ages_ms.dtype == np.float64 and ages_ms.shape == age_ids.shape
            and np.all(np.isfinite(ages_ms)) and np.all(ages_ms >= 0), "invalid archived track ages")
    with np.load(raw_eq4, allow_pickle=False) as arrays:
        raw_ids, windows, raw_xy = (arrays[key] for key in ("track_ids", "window_indices", "xy"))
    require(raw_ids.dtype == windows.dtype == np.int64 and np.array_equal(raw_ids, ids)
            and np.array_equal(windows, np.repeat(np.arange(1, len(offsets), dtype=np.int64), np.diff(offsets)))
            and raw_xy.dtype == np.float64 and raw_xy.shape == (len(ids), 2)
            and np.all(np.isfinite(raw_xy)), "raw Eq. (4) archive disagrees with corrected observation keys")
    longest = np.lexsort((age_ids, -ages_ms))[:10]
    results = []
    for idx in longest:
        track = int(age_ids[idx])
        selected = raw_ids == track
        xy = raw_xy[selected]
        span = np.ptp(xy, axis=0) if xy.size else (None, None)
        results.append({"track_id": track, "age_ms": float(ages_ms[idx]),
                        "observed_window_count": int(np.count_nonzero(selected)),
                        "raw_eq4_x_extent_px": float(span[0]) if span[0] is not None else None,
                        "raw_eq4_y_extent_px": float(span[1]) if span[1] is not None else None})
    return results


def track_support(offsets, track_ids, ages_ids):
    require(offsets.ndim == track_ids.ndim == ages_ids.ndim == 1
            and offsets.dtype == track_ids.dtype == ages_ids.dtype == np.int64
            and 1 < len(offsets) <= 4001 and offsets[0] == 0 and offsets[-1] == len(track_ids)
            and np.all(np.diff(offsets) >= 0) and np.all(track_ids >= 0)
            and np.all(ages_ids >= 0) and len(set(ages_ids)) == len(ages_ids), "invalid archived track index")
    inverted = defaultdict(list)
    points_per_view = np.diff(offsets)
    for window, (begin, end) in enumerate(zip(offsets[:-1], offsets[1:])):
        tracks = track_ids[begin:end]
        require(len(set(tracks)) == len(tracks), "duplicate track within an image")
        for track in tracks:
            inverted[int(track)].append(window)
    require(inverted.keys() <= set(ages_ids), "view track ID not present in track ages")
    support = np.zeros((len(points_per_view), len(points_per_view)), dtype=np.uint32)
    occupancies, holes, spans, densities, contributions = [], [], [], [], []
    for windows in inverted.values():
        n = len(windows)
        span = windows[-1] - windows[0] + 1
        occupancies.append(n)
        holes.append(span - n)
        spans.append(span)
        densities.append(n / span)
        contributions.append(n * (n - 1) // 2)
        support[np.ix_(windows, windows)] += 1

    total = sum(contributions)
    max_occupancy = max(occupancies, default=0)
    return support, points_per_view, {
        "archived_tracks": len(ages_ids), "tracks_with_at_least_one_observed_window": len(occupancies),
        "tracks_with_at_least_two_observed_windows": sum(value >= 2 for value in occupancies),
        "occupied_windows_per_observed_track": quantiles(occupancies),
        "first_through_last_window_span_per_observed_track": quantiles(spans),
        "unobserved_windows_within_span_per_observed_track": quantiles(holes),
        "occupancy_fraction_within_span_per_observed_track": quantiles(densities),
        "raw_rows_from_sum_choose_k_2": total,
        "maximum_observed_windows_of_any_track": max_occupancy,
        "top1_share_of_raw_rows": max(contributions, default=0) / total if total else None,
        "top5_share_of_raw_rows": sum(sorted(contributions, reverse=True)[:5]) / total if total else None,
    }


def measure(views, ages, raw_eq4, db=None):
    with np.load(views, allow_pickle=False) as archived_views, np.load(ages, allow_pickle=False) as archived_ages:
        offsets, ids = archived_views["offsets"], archived_views["track_ids"]
        age_ids, ages_ms = archived_ages["track_ids"], archived_ages["duration_ms"]
        support, features, tracks = track_support(offsets, ids, age_ids)
        tracks["top_10_by_complete_archive_age"] = longest_tracks(offsets, ids, age_ids, ages_ms, raw_eq4)
    if db is None:
        return {"status": "frontend_only", "windows": len(features), "observations": int(features.sum()),
                "observations_per_window": quantiles(features), "track_structure": tracks,
                "gates": {q: {"windows_with_enough_observations": int(np.count_nonzero(features >= q)),
                              "pairs_with_enough_shared_track_ids": int(np.count_nonzero(np.triu(support >= q, k=1)))}
                          for q in GATES}}
    for suffix in ("-wal", "-shm", "-journal"):
        sidecar = db.with_name(db.name + suffix)
        require(not sidecar.exists() and not sidecar.is_symlink(), "database journal/sidecar exists")

    lag_templates = {"positive_raw_pairs": 0, "raw_rows": 0, "positive_verified_pairs": 0, "verified_rows": 0, **{
        key: 0 for q in GATES for key in (f"raw_pairs_ge_{q}", f"verified_non_watermark_pairs_ge_{q}")
    }}
    lags = [lag_templates.copy() for _ in LAG_LABELS]
    raw_lags, verified_lags = Counter(), Counter()
    gate_raw_lags, gate_verified_lags = {q: Counter() for q in GATES}, {q: Counter() for q in GATES}
    counts, verified, geometries, pairs = Counter(), Counter(), Counter(), 0
    top = np.triu(support, k=1)
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro&immutable=1", uri=True)) as handle:
        handle.execute("PRAGMA query_only=ON")
        handle.execute("PRAGMA trusted_schema=OFF")
        keypoints = handle.execute("SELECT image_id,rows FROM keypoints ORDER BY image_id")
        require(list(keypoints) == list(enumerate(map(int, features), 1)), "SQLite keypoint counts differ")
        last = 0
        for pair, raw_rows, inliers, geometry in handle.execute(
            "SELECT m.pair_id,m.rows,g.rows,g.config FROM matches m "
            "LEFT JOIN two_view_geometries g USING(pair_id) ORDER BY m.pair_id"
        ):
            i, j = divmod(pair, MAX_IMAGE_ID)
            require(pair > last and 1 <= i < j <= len(features) and type(raw_rows) is int and raw_rows > 0
                    and raw_rows == top[i - 1, j - 1] and type(inliers) is int and 0 <= inliers <= raw_rows
                    and type(geometry) is int, "SQLite pair disagrees with independent track support")
            last = pair
            pairs += 1
            counts[raw_rows] += 1
            verified[inliers] += 1
            geometries[geometry] += 1
            lag = j - i
            raw_lags[lag] += 1
            if inliers > 0:
                verified_lags[lag] += 1
            bin_id = sum(lag > edge for edge in LAG_EDGES)
            row = lags[bin_id]
            row["positive_raw_pairs"] += 1
            row["raw_rows"] += raw_rows
            row["positive_verified_pairs"] += int(inliers > 0)
            row["verified_rows"] += inliers
            for gate in GATES:
                if raw_rows >= gate:
                    row[f"raw_pairs_ge_{gate}"] += 1
                    gate_raw_lags[gate][lag] += 1
                if inliers >= gate and geometry != WATERMARK:
                    row[f"verified_non_watermark_pairs_ge_{gate}"] += 1
                    gate_verified_lags[gate][lag] += 1
        require(handle.execute("SELECT count(*) FROM two_view_geometries").fetchone() == (pairs,),
                "archived geometry pair set differs")

    raw_rows = sum(n * frequency for n, frequency in counts.items())
    require(pairs == np.count_nonzero(top) and int(top.sum()) == raw_rows == tracks["raw_rows_from_sum_choose_k_2"],
            "pair counts do not close against independent incidence and track combinatorics")
    gates = {}
    for gate in GATES:
        windows = int(np.count_nonzero(features >= gate))
        capacity = windows * (windows - 1) // 2
        raw = sum(row[f"raw_pairs_ge_{gate}"] for row in lags)
        it = sum(row[f"verified_non_watermark_pairs_ge_{gate}"] for row in lags)
        require(0 <= it <= raw <= capacity, "gate counts do not respect the necessary count bound")
        gates[gate] = {"windows_with_enough_observations": windows, "potential_pairs_if_identity_ignored": capacity,
                       "pairs_with_enough_shared_track_ids": raw, "non_watermark_pairs_with_enough_inlier_rows": it,
                       "raw_pair_lag_quantiles_windows": histogram_quantiles(gate_raw_lags[gate]),
                       "verified_non_watermark_pair_lag_quantiles_windows": histogram_quantiles(
                           gate_verified_lags[gate])}
    return {
        "status": "available",
        "windows": len(features), "observations": int(features.sum()), "observations_per_window": quantiles(features),
        "track_structure": tracks, "gates": gates, "raw_pairs": pairs, "raw_rows": raw_rows,
        "inlier_rows": sum(n * frequency for n, frequency in verified.items()),
        "raw_pair_support_histogram": dict(sorted(counts.items())),
        "verified_pair_inliers_histogram_including_zero": dict(sorted(verified.items())),
        "raw_pair_support_quantiles_positive_only": histogram_quantiles(counts),
        "verified_pair_inlier_quantiles_positive_only": histogram_quantiles(
            {key: count for key, count in verified.items() if key > 0}),
        "raw_pair_lag_quantiles_windows": histogram_quantiles(raw_lags),
        "positive_verified_pair_lag_quantiles_windows": histogram_quantiles(verified_lags),
        "geometry_config_histogram": dict(sorted(geometries.items())),
        "lag_distribution_windows": dict(zip(LAG_LABELS, lags)),
    }


def inputs_for_scene(root, scene, row, reported):
    worker = root / "scenes" / scene / "worker"
    if reported["frontend_diagnostics"]["status"] != "available":
        return None
    checkpoint = row["stage_checkpoints"][1]
    require(checkpoint["stage"] == "frontend", "unexpected completed checkpoint")
    path = worker / "stages/02_frontend.stage.json"
    record = packet(path, checkpoint["artifact"]["sha256"])["record"]
    require(record["status"] == "completed", "frontend not completed")
    geom = reported["colmap_saved_diagnostics"]
    db = worker / "work/03_colmap_execute/database.db"
    return archive_inputs(worker, record, db, geom["artifacts"]["database"] if geom["status"] == "available" else None)


def archive_inputs(worker, front, db, expected_db):
    views = stage_asset(worker, front, "views", "work/02_frontend/views.npz")
    ages = stage_asset(worker, front, "track_ages", "work/02_frontend/track_ages.npz")
    raw_eq4 = stage_asset(worker, front, "raw_eq4_observations", "work/02_frontend/raw_eq4_observations.npz")
    result = {"views": views, "track_ages": ages, "raw_eq4": raw_eq4}
    if expected_db is not None:
        result["database"] = (db, bound(db, expected_db))
    return result


def measure_bound(files):
    result = measure(*(files[key][0] for key in ("views", "track_ages", "raw_eq4")),
                     db=files.get("database", (None, None))[0])
    result["source_artifacts"] = {key: bound(path, known) for key, (path, known) in files.items()}
    return result


def synthetic_control(root, comparison_path):
    comparison = packet(comparison_path, D016_SHA)
    require(comparison["status"] == "exact_match" and not comparison["public_data_used"], "unverified D-016")
    native = comparison["native"]["evidence_sha256"]
    worker = root / "worker"
    evidence = packet(worker / "distorted_fixture_evidence.json", native["distorted_fixture_evidence"])
    scene = packet(worker / "scene_result.json", native["scene_result"])
    container = packet(root / "container_result.json", native["container_result"])
    require(evidence["status"] == "passed" and scene["status"] == "completed" and container["container_removed"],
            "D-016 did not complete")
    front, colmap = [next(stage for stage in scene["stages"] if stage["stage"] == key)
                     for key in ("frontend", "colmap_execute")]
    db = worker / "work/03_colmap_execute/database.db"
    result = measure_bound(archive_inputs(worker, front, db, colmap["output_files"]["database"]))
    require(result["raw_pairs"] == comparison["sqlite_tables"]["matches"]["rows"], "D-016 pair count differs")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=("archived", "figure7"), default="archived")
    for key in ("--run-root", "--report"):
        parser.add_argument(key, type=Path, required=True)
    for key in ("--d016-attempt", "--d016-comparison"):
        parser.add_argument(key, type=Path)
    opts = parser.parse_args()
    if (opts.scope == "archived") != bool(opts.d016_attempt and opts.d016_comparison):
        parser.error("give both D-016 inputs for archived and neither for figure7")
    if opts.scope == "figure7" and (opts.d016_attempt or opts.d016_comparison):
        parser.error("D-016 inputs are not used for figure7")
    run, report = opts.run_root.resolve(strict=True), opts.report.resolve(strict=True)
    report_identity = identity(report)
    published = packet(report, REPORT_SHA if opts.scope == "archived" else report_identity["sha256"])
    summary = packet(run / "summary.json", published["summary"]["sha256"])
    ledger = packet(run / "ledger.json", published["ledger"]["sha256"])
    scenes = SCENES if opts.scope == "archived" else FIGURE7_SCENES
    run_scope = "review" if opts.scope == "archived" else "figure7"
    require(published["schema"] == f"esfo-topspin-{run_scope}-report-v1"
            and published.get("scope", run_scope) == summary["scope"] == ledger["scope"] == run_scope
            and tuple(published["scene_order"]) == tuple(summary["scene_order"]) == scenes
            and published["terminal"] is True and summary["terminal"] is True and published["partial"] is False
            and published["dataset_attribution"] == summary["dataset_attribution"]
            and ledger["scenes"] == summary["scenes"], "not the frozen completed diagnostic")
    outputs = {}
    for scene in scenes:
        reported = published["scenes"][scene]
        require(reported["container_cleanup_confirmed"] is True, "mutable or unsafe archive")
        files = inputs_for_scene(run, scene, summary["scenes"][scene], reported)
        outputs[scene] = {"status": "unavailable", "reason": "no_verified_completed_frontend"} if files is None else (
            measure_bound(files))
        result = outputs[scene]
        if result["status"] == "available":
            expected = reported["colmap_saved_diagnostics"]["value"]
            require(result["raw_pairs"] == expected["raw_pair_count"]
                    and result["raw_rows"] == expected["raw_correspondence_row_count"]
                    and result["inlier_rows"] == expected["verified_inlier_row_count"], "archived pair sums differ")
    if opts.scope == "archived":
        require(all(result["status"] == "available" for result in outputs.values()), "incomplete original archive")
        control = synthetic_control(opts.d016_attempt.resolve(strict=True), opts.d016_comparison.resolve(strict=True))
    else:
        control = None
    bound(run / "summary.json", published["summary"])
    bound(run / "ledger.json", published["ledger"])
    bound(report, report_identity)
    print(json.dumps({
        "schema": "esfo-archived-shared-track-support-v1", "scope": "read_only_archive_localization",
        "run_scope": run_scope,
        "window_ms": WINDOW_MS, "fixed_count_gates": list(GATES), "public_scene_results": outputs,
        "synthetic_positive_control_d016": control, "source_summary": published["summary"],
        "source_terminal_report_sha256": report_identity["sha256"],
        "source_d016_comparison_sha256": D016_SHA if control is not None else None,
        "topspin_attribution": published["dataset_attribution"],
        "interpretation_limits": [
            "Potential pairs count is a necessary per-window upper bound, not an actual alternative matching run.",
            "Count gates do not substitute for geometry, triangulation or registration requirements.",
            "Longest-track age is last minus first associated corner event, not continuous visibility.",
            "Raw Eq. (4) extents are full-archive max minus min per image axis; no revolution is selected.",
            "Track identity correctness cannot be checked without an independent reference.",
            "D-016 is a synthetic positive control; it is not evidence of TOPSPIN accuracy.",
        ],
    }, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
