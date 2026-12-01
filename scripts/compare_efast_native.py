"""Compare the two eFAST implementations on the frozen D-016 synthetic fixture.

Run with ``python -m scripts.compare_efast_native`` from a checkout with the
native extension built. Use ``--efast-only`` for the full-sequence detector
and SAE comparison without the second, independent downstream stage runs.
No public scene, COLMAP executable, or optimization is used by this tool.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from time import perf_counter
from typing import Any
from unittest.mock import patch

import numpy as np

from esfo import frontend
from esfo.colmap import (
    build_undistorted_views, expected_raw_correspondence_count,
    iter_matches_importer_lines,
)
from esfo.config import REFERENCE_FRONTEND
from esfo.data import EventSequence
from esfo.efast import EFastDetector, native_available
from esfo.provenance import canonical_hash, code_identity, dependency_manifest, file_sha256
from esfo.topspin_input import load_topspin_scene
from scripts import run_topspin_distorted_fixture as fixture


_STAGES = (
    ("_density_filter_unchecked", "density"),
    ("_cluster_corners_unchecked", "clustering"),
    ("_merge_clusters_unchecked", "association"),
    ("_track_observations_unchecked", "eq4_observations"),
)


def _array(array: np.ndarray) -> dict[str, Any]:
    """Include shape, dtype and exact bytes, with no float rounding."""
    return {
        "shape": list(array.shape), "dtype": array.dtype.str,
        "sha256": hashlib.sha256(array.tobytes(order="C")).hexdigest(),
    }


def _detect_and_time(detector, events, times):
    start = perf_counter()
    mask = detector.detect_events(events)
    times["efast"] = perf_counter() - start
    return mask


def _run(events: EventSequence, implementation: str, *, efast_only: bool):
    times: dict[str, float] = {}
    if efast_only:
        relative = events.to_relative_ms(REFERENCE_FRONTEND.timestamp_scale_us_to_ms)
        detector = EFastDetector(events.width, events.height, implementation=implementation)
        if detector.implementation != implementation:
            raise RuntimeError("detector did not select the requested implementation")
        mask = _detect_and_time(detector, relative, times)
        return mask, detector.sae, None, times

    # Run the unchanged production front end once per implementation. Only the
    # constructed detector is selected explicitly; instrumentation forwards
    # every input and result and never modifies the downstream algorithms.
    base = frontend._EFastDetectorUnchecked
    detectors = []

    class TimedDetector(base):
        def __init__(self, *args, **kwargs):
            kwargs["implementation"] = implementation
            super().__init__(*args, **kwargs)
            if self.implementation != implementation:
                raise RuntimeError("detector did not select the requested implementation")
            detectors.append(self)

        def detect_events(self, relative):
            start = perf_counter()
            mask = super().detect_events(relative)
            times["efast"] = perf_counter() - start
            return mask

    def instrument(function, name):
        def invoke(*args, **kwargs):
            start = perf_counter()
            result = function(*args, **kwargs)
            times[name] = perf_counter() - start
            return result
        return invoke

    with ExitStack() as stack:
        stack.enter_context(patch.object(frontend, "_EFastDetectorUnchecked", TimedDetector))
        for name, key in _STAGES:
            stack.enter_context(patch.object(frontend, name, instrument(getattr(frontend, name), key)))
        start = perf_counter()
        result = frontend.run_frontend_raw(events)
        times["frontend_total"] = perf_counter() - start
    if len(detectors) != 1 or set(times) != {"efast", "frontend_total", *(key for _, key in _STAGES)}:
        raise RuntimeError("unexpected front-end stage sequence")
    return result.corner_mask, detectors[0].sae, result, times


def _point_rows(item):
    return {key: _array(getattr(item, key)) for key in (
        "event_indices", "source_indices", "points_txy",
    )}


def _downstream(events: EventSequence, result) -> dict[str, Any]:
    """Digest track membership, observations and actual COLMAP text order."""
    duration_ms = (int(events.t_us[-1]) - int(events.t_us[0])) / 1000.0
    views = build_undistorted_views(
        result.observations,
        max_window_index=math.floor(duration_ms / REFERENCE_FRONTEND.track_window_ms) - 1,
        calibration=fixture.CALIBRATION,
    )
    digest = hashlib.sha256()
    pairs, rows = 0, 0
    for line in iter_matches_importer_lines(views):
        digest.update(line.encode("utf-8"))
        if line == "\n":
            pairs += 1
        elif not line.startswith("window_"):
            rows += 1
    if rows != expected_raw_correspondence_count(views):
        raise RuntimeError("COLMAP raw correspondence count changed")
    density = result.density
    clustering = result.clustering
    association = result.association
    return {
        "density": {
            "kept_count": len(density.kept_indices),
            "arrays": {key: _array(getattr(density, key)) for key in (
                "corner_indices", "scores", "thresholds", "keep", "kept_indices",
            )},
        },
        "clustering": {
            "cluster_count": len(clustering.clusters),
            "corner_indices": _array(clustering.corner_indices),
            "labels": _array(clustering.labels),
            "ordered_clusters_sha256": canonical_hash([
                {"id": item.cluster_id, **_point_rows(item)} for item in clustering.clusters
            ]),
            "metadata_sha256": canonical_hash(clustering.metadata),
        },
        "association": {
            "track_count": len(association.tracks), "edge_count": len(association.edges),
            "ordered_edges_sha256": canonical_hash(association.edges),
            "ordered_components_sha256": canonical_hash(association.components),
            "ordered_tracks_sha256": canonical_hash([
                {"id": item.track_id, "cluster_ids": item.cluster_ids, **_point_rows(item)}
                for item in association.tracks
            ]),
            "diagnostics_sha256": canonical_hash(association.diagnostics),
        },
        "eq4": {
            "observation_count": len(result.observations),
            "ordered_observations_sha256": canonical_hash(result.observations),
        },
        "corrected_colmap_views": {
            "view_count": len(views),
            "ordered_views_sha256": canonical_hash([
                {"image_id": view.image_id, "window": view.window_index,
                 "time_ms": view.time_ms, "name": view.image_name,
                 "track_ids": _array(view.track_ids), "xy": _array(view.keypoints_xy)}
                for view in views
            ]),
        },
        "colmap_raw_matches": {
            "pair_count": pairs, "row_count": rows, "text_sha256": digest.hexdigest(),
        },
    }


def compare(*, efast_only: bool = False, fixture_root: Path | None = None) -> dict[str, Any]:
    if not native_available():
        raise RuntimeError("native eFAST must be built before running this audit")
    spec = importlib.util.find_spec("esfo._efast_native")
    if spec is None or spec.origin is None:
        raise RuntimeError("cannot bind native binary identity")
    script = Path(__file__).resolve()
    repo = script.parents[1]
    code = code_identity(repo)
    script_sha256 = file_sha256(script)
    binary_sha256 = file_sha256(spec.origin)
    if fixture_root is None:
        rows, _ = fixture.build_fixture()
        events = EventSequence.from_arrays(*rows.T, width=fixture.WIDTH, height=fixture.HEIGHT)
        adapter = "frozen_integer_generator"
    else:
        events = load_topspin_scene(fixture.verified_fixture(fixture_root))
        adapter = "verified_synthetic_csv_adapter"
    event_hash = fixture._integer_identity(np.column_stack((events.t_us, events.x, events.y, events.p)))
    if len(events) != fixture.EVENT_COUNT or event_hash != fixture.EVENTS_INTEGER_SHA256:
        raise ValueError("wrong or incomplete frozen synthetic event input")

    python_mask, python_sae, python_result, python_times = _run(events, "python", efast_only=efast_only)
    native_mask, native_sae, native_result, native_times = _run(events, "native", efast_only=efast_only)
    if _array(python_mask) != _array(native_mask) or _array(python_sae) != _array(native_sae):
        raise ValueError("eFAST implementations disagree on the corner mask or final SAE")
    downstream = None
    if not efast_only:
        downstream = _downstream(events, python_result)
        other = _downstream(events, native_result)
        changed = [key for key in downstream if downstream[key] != other[key]]
        if changed:
            raise ValueError(f"downstream outputs differ: {', '.join(changed)}")

    if (code != code_identity(repo) or script_sha256 != file_sha256(script)
            or binary_sha256 != file_sha256(spec.origin)):
        raise RuntimeError("source, checkout state, or native binary changed during the audit")
    runtime = dependency_manifest(names=("numpy", "scipy", "hdbscan", "Cython", "opencv-python-headless"))
    runtime["python"].pop("executable", None)
    return {
        "schema": "esfo-efast-native-comparison-v1",
        "scope": "detector_only" if efast_only else "detector_through_colmap_input",
        "fixture": {"profile": fixture.PROFILE, "adapter": adapter, "event_count": len(events),
                    "integer_event_sha256": event_hash},
        "public_data_used": False, "colmap_executed": False, "lm_executed": False,
        "code": code, "audit_script_sha256": script_sha256,
        "native_binary_sha256": binary_sha256, "runtime": runtime,
        "identical": True, "corner_count": int(np.count_nonzero(python_mask)),
        "corner_mask": _array(python_mask), "final_sae": _array(python_sae),
        "downstream": downstream,
        "wall_seconds": {"python": python_times, "native": native_times},
        "efast_wall_speedup": python_times["efast"] / native_times["efast"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efast-only", action="store_true")
    parser.add_argument("--fixture-root", type=Path, help="verified D-016 synthetic input only")
    args = parser.parse_args()
    result = compare(efast_only=args.efast_only, fixture_root=args.fixture_root)
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
