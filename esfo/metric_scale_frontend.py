"""Single-condition, experimental Fig. 7 probe; never a reference worker.

There is no parameter search here. The CLI consumes one previously named
complete recording. Only the spatial/temporal metric (not the physical
eFAST timeline, observation timestamps, or camera model) may vary.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import replace
import hashlib
import math
from pathlib import Path
from types import MappingProxyType

import numpy as np

from .colmap import Calibration, IndexedView, build_undistorted_views
from .config import REFERENCE_FRONTEND
from .data import EventSequence
from .experimental import run_frontend_raw_sensitivity
from .frontend import FrontendResult, run_frontend_raw
from .provenance import atomic_write_json, canonical_hash, file_sha256
from .topspin_input import inspect_topspin_scene, load_topspin_scene
from .topspin_supervisor import assert_topspin_container_memory_limit
from .topspin_worker import _write_raw_eq4_observations, _write_views


SCENE = "hubble-diagonal-fast"
UNITS = MappingProxyType({"s": 1e-6, "ms": 1e-3, "us": 1.0})
# Committed Fig. 7 artifact identities, not hashes read from candidate inputs.
_BASELINE = MappingProxyType({
    "raw_eq4_observations": "d7cc7139d09895636d3b195611497294ca2ad91a72536dac290e902a556623bb",
    "views": "9640eaf10986422047602f5bc896a9aa73d00477ba371d4b83b89b3de889c2cb",
    "track_ages": "44ac8b880a82bc76975d4032c690d0787547c8bddc9b3d5243cff7edce7d41e9",
})
_ORIGINAL_INPUT = MappingProxyType({
    "archive": "78ebe41ea48f9a164529e4cf9057e6b944f92285c4f7a1a165f1f3a178d0439e",
    "events.npz": "23139fadd311016dc42ad8e2a9bb015002cc7e0f0af5faf62e432b207d59f5d4",
    "calib.txt": "cdbe1b14b8d7ec73bd105007995ecc12214dbee088a9caa154f6c14dca9a20ec",
})


def _support_stats(values: np.ndarray) -> dict:
    return {
        "total": int(values.sum()), "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)), "max": int(values.max()),
        "windows_ge_15": int(np.count_nonzero(values >= 15)),
        "windows_ge_25": int(np.count_nonzero(values >= 25)),
    }


def _window_support(
    events: EventSequence, result: FrontendResult, n_windows: int,
) -> tuple[np.ndarray, np.ndarray]:
    # Compute per-cluster support from original INTEGER microseconds, not from
    # scaled cluster point times. Eq. (4) uses (k*30 ms, (k+1)*30 ms].
    # Allocate only the current cluster's event slice, not another full cloud.
    edges_us = np.arange(n_windows + 2, dtype=np.int64) * 30_000
    before = np.zeros(n_windows, dtype=np.int64)
    for cluster in result.clustering.clusters:
        t_us = events.t_us[cluster.event_indices] - events.t_us[0]
        windows = np.unique(np.searchsorted(edges_us, t_us, side="left") - 1)
        before[windows[(1 <= windows) & (windows <= n_windows)] - 1] += 1
    after = np.zeros_like(before)
    for obs in result.observations:
        if not 1 <= obs.window_index <= n_windows:
            raise ValueError("Eq. (4) observation outside the physical timeline")
        after[obs.window_index - 1] += 1
    if np.any(after > before):
        raise ValueError("merged tracks occupy more windows than their member clusters")
    return before, after


def _require_exact_arrays(frozen: Path, candidate: Path) -> None:
    with np.load(frozen, allow_pickle=False) as first, np.load(candidate, allow_pickle=False) as second:
        if (sorted(first.files) != sorted(second.files)
                or len(set(first.files)) != len(first.files)):
            raise ValueError("archived baseline: NPZ fields differ")
        for key in sorted(first.files):
            a, b = first[key], second[key]
            if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
                raise ValueError(f"archived baseline: {key} differs at byte level")


def _expected_raw_counts(views: Sequence[IndexedView]) -> tuple[int, int]:
    """Exact potential positive pairs and rows, before COLMAP, not inliers.

    Use one bit per logical window for each track. Unioning these bitsets
    counts a pair once even if multiple tracks share it. Counting two-window
    combinations per track counts each raw match row once. This avoids a
    Python object per pair and allocation proportional to the largest track ID.
    IndexedView enforces unique track IDs within a window.
    """
    if len({view.image_id for view in views}) != len(views):
        raise ValueError("duplicate image ID")
    occupancy: dict[int, int] = {}
    for index, view in enumerate(views):
        bit = 1 << index
        for track in view.track_ids:
            key = int(track)
            occupancy[key] = occupancy.get(key, 0) | bit
    rows = sum(math.comb(mask.bit_count(), 2) for mask in occupancy.values())
    pairs = 0
    for index, view in enumerate(views):
        joined = 0
        for track in view.track_ids:
            joined |= occupancy[int(track)]
        pairs += (joined >> (index + 1)).bit_count()
    return pairs, rows


def _write_physical_track_ages(path: Path, result: FrontendResult, events: EventSequence) -> None:
    # Recreate the frozen worker's last-minus-first *relative milliseconds*,
    # with each endpoint divided before subtraction for exact ms parity. Do
    # not subtract scaled metric coordinates (s and us have different units).
    first = int(events.t_us[0])
    tracks = result.association.tracks
    def ms(index):
        return (int(events.t_us[index]) - first) / 1000.
    np.savez(path, track_ids=np.asarray([t.track_id for t in tracks], dtype=np.int64),
             duration_ms=np.asarray([ms(t.event_indices[-1]) - ms(t.event_indices[0])
                                     for t in tracks], dtype=np.float64))


def evaluate_frontend(
    events: EventSequence, calibration: Calibration, unit: str, output: Path,
) -> dict:
    """Synthetic-testable core; owns a fresh directory and never repeats scenes."""
    scale = UNITS[unit]
    if len(events) < 2:
        raise ValueError("need at least one complete Eq. (4) window")
    duration_us = int(events.t_us[-1]) - int(events.t_us[0])
    n_windows = math.floor((duration_us / 1000.) / REFERENCE_FRONTEND.track_window_ms) - 1
    if n_windows < 1:
        raise ValueError("need at least one complete Eq. (4) window")
    output.mkdir(exist_ok=False)
    if unit == "ms":
        result = run_frontend_raw(events)
    else:
        result = run_frontend_raw_sensitivity(
            events, replace(REFERENCE_FRONTEND, timestamp_scale_us_to_ms=scale),
        ).result
    views = build_undistorted_views(result.observations, max_window_index=n_windows, calibration=calibration)
    _write_views(output / "views.npz", views)
    _write_raw_eq4_observations(output / "raw_eq4_observations.npz", result.observations)
    _write_physical_track_ages(output / "track_ages.npz", result, events)
    positive_pairs, raw_rows = _expected_raw_counts(views)
    before, after = _window_support(events, result, n_windows)
    np.savez(output / "window_support.npz", window_index=np.arange(1, n_windows + 1),
             clusters_before_merge=before, observations_after_merge=after)
    keys = ("views", "raw_eq4_observations", "window_support", "track_ages")
    artifacts = {}
    for key in keys:
        path = output / f"{key}.npz"
        artifacts[key] = {"sha256": file_sha256(path), "size_bytes": path.stat().st_size}
    return {
        "schema": "esfo-fig7-metric-frontend-v1", "evidence_class": "experimental_diagnostic",
        "unit": unit, "metric_units_per_us": scale, "whole_sequence": True,
        "event_count": len(events), "duration_us": duration_us, "window_width_ms": REFERENCE_FRONTEND.track_window_ms,
        "corner_count": int(np.count_nonzero(result.corner_mask)),
        "corner_mask_sha256": hashlib.sha256(memoryview(result.corner_mask)).hexdigest(),
        "density_kept_corner_count": result.density.kept_indices.size,
        "hdbscan_noise_count": int(result.clustering.metadata["noise_count"]),
        "cluster_count": len(result.clustering.clusters), "track_count": len(result.association.tracks),
        "logical_window_count": n_windows, "observation_count": len(result.observations),
        "expected_positive_raw_pairs": positive_pairs, "expected_raw_correspondence_rows": raw_rows,
        "events_in_eq4_observations": sum(obs.event_count for obs in result.observations),
        "before_track_merge_hdbscan_clusters": _support_stats(before),
        "after_track_merge_observations": _support_stats(after),
        "windows_reduced": int(np.count_nonzero(before != after)),
        "max_reduction": int((before - after).max()), "artifacts": artifacts,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--unit", choices=tuple(UNITS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline-eq4", type=Path)
    parser.add_argument("--baseline-views", type=Path)
    parser.add_argument("--baseline-track-ages", type=Path,
                        help="defaults to track_ages.npz beside --baseline-views (ms only)")
    args = parser.parse_args(argv)
    ages = args.baseline_track_ages
    if ages is None and args.baseline_views is not None:
        ages = args.baseline_views.with_name("track_ages.npz")
    refs = {"raw_eq4_observations": args.baseline_eq4, "views": args.baseline_views, "track_ages": ages}
    if any((args.unit == "ms") != (value is not None) for value in refs.values()):
        parser.error("ms requires archived Eq4, views and track ages; s/us accept none")
    if args.output.exists():
        raise FileExistsError(args.output)
    assert_topspin_container_memory_limit()
    if args.unit == "ms":
        for name, path in refs.items():
            if file_sha256(path) != _BASELINE[name]:
                raise ValueError(f"original Fig. 7 {name} identity differs")
    scene = inspect_topspin_scene(args.raw_root, args.archive_root, SCENE)
    identity = scene.input_identity
    if (identity["archive"]["sha256"] != _ORIGINAL_INPUT["archive"]
            or any(identity["converted_files"][name]["sha256"] != _ORIGINAL_INPUT[name]
                   for name in ("events.npz", "calib.txt"))):
        raise ValueError("Fig. 7 input identity differs from the frozen recording")
    summary = evaluate_frontend(load_topspin_scene(scene), scene.calibration, args.unit, args.output)
    if args.unit == "ms":
        for name, path in refs.items():
            _require_exact_arrays(path, args.output / f"{name}.npz")
        if summary["artifacts"]["track_ages"]["sha256"] != _BASELINE["track_ages"]:
            raise ValueError("candidate track-ages archive differs from the frozen bytes")
    summary.update(scene=SCENE, input_identity_sha256=canonical_hash(identity),
                   archived_ms_arrays_exact=True if args.unit == "ms" else None)
    # No success marker for incomplete computations or failed parity.
    atomic_write_json(args.output / "summary.json", summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
