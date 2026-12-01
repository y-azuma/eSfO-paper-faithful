"""Compare the Eq. (3) candidate searches on the frozen D-016 fixture.

Run ``python -m scripts.compare_association_time_index`` with the native
eFAST extension built. Only association is timed for the speedup; both
searches receive the same clusters from one frozen front-end prefix. No
public data, COLMAP process, or orbit optimization is used here.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from esfo import frontend
from esfo.config import REFERENCE_FRONTEND
from esfo.data import EventSequence
from esfo.efast import EFastDetector, native_available
from esfo.provenance import canonical_hash, code_identity, dependency_manifest, file_sha256
from esfo.topspin_input import load_topspin_scene
from scripts import run_topspin_distorted_fixture as fixture
from scripts.compare_efast_native import _array, _downstream


def _compare_searches(events: EventSequence) -> dict[str, Any]:
    """Run the common stages once, then compare both unchanged result paths."""
    config = REFERENCE_FRONTEND
    relative = events.to_relative_ms(config.timestamp_scale_us_to_ms)
    detector = EFastDetector(events.width, events.height, implementation="native")
    corner_mask = detector.detect_events(relative)
    corner_mask.setflags(write=False)
    density = frontend._density_filter_unchecked(relative, np.flatnonzero(corner_mask), config)
    clustering = frontend._cluster_corners_unchecked(relative, density.kept_indices, config)
    clusters = clustering.clusters
    descriptors = np.asarray([
        cluster.descriptor(config.association_descriptor_events) for cluster in clusters
    ], dtype=np.float64).reshape((-1, 2, 3))

    associations, times = {}, {}
    for method in ("exhaustive", "time_index"):
        start = perf_counter()
        associations[method] = frontend._merge_clusters_unchecked(
            clusters, n_sigma=config.association_descriptor_events,
            phi=config.association_radius, candidate_search=method,
        )
        times[method] = perf_counter() - start

    reports = {}
    for method, association in associations.items():
        observations = frontend._track_observations_unchecked(
            association.tracks, sequence_duration_ms=relative.duration_ms,
            delta_t_ms=config.track_window_ms,
        )
        result = frontend.FrontendResult(corner_mask, density, clustering, association, observations)
        reports[method] = _downstream(events, result)
        reports[method]["association"]["exact_distance_bytes"] = _array(np.asarray([
            edge.distance for edge in association.edges
        ], dtype=np.float64))
        reports[method]["eq4"]["exact_time_xy_bytes"] = _array(np.asarray([
            (observation.time_ms, observation.x, observation.y) for observation in observations
        ], dtype=np.float64).reshape((-1, 3)))

    baseline, indexed = reports["exhaustive"], reports["time_index"]
    changed = [key for key in baseline if baseline[key] != indexed[key]]
    if changed:
        raise ValueError(f"downstream outputs differ: {', '.join(changed)}")
    return {
        "corner_count": int(np.count_nonzero(corner_mask)),
        "corner_mask": _array(corner_mask),
        "shared_descriptors": _array(descriptors),
        "ordered_descriptor_cluster_ids_sha256": canonical_hash([
            cluster.cluster_id for cluster in clusters
        ]),
        "downstream": baseline,
        "association_wall_seconds": times,
        "association_wall_speedup": times["exhaustive"] / times["time_index"],
    }


def compare(*, fixture_root: Path | None = None) -> dict[str, Any]:
    if not native_available():
        raise RuntimeError("native eFAST must be built before running this audit")
    spec = importlib.util.find_spec("esfo._efast_native")
    if spec is None or spec.origin is None:
        raise RuntimeError("cannot bind native binary identity")
    script = Path(__file__).resolve()
    repo = script.parents[1]
    helper = script.with_name("compare_efast_native.py")
    code = code_identity(repo)
    script_sha256 = file_sha256(script)
    helper_sha256 = file_sha256(helper)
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

    result = _compare_searches(events)
    if (code != code_identity(repo) or script_sha256 != file_sha256(script)
            or helper_sha256 != file_sha256(helper) or binary_sha256 != file_sha256(spec.origin)):
        raise RuntimeError("source, checkout state, audit script, or native binary changed during the audit")
    runtime = dependency_manifest(names=("numpy", "scipy", "hdbscan", "Cython", "opencv-python-headless"))
    runtime["python"].pop("executable", None)
    return {
        "schema": "esfo-association-time-index-comparison-v1",
        "scope": "association_through_colmap_input",
        "fixture": {"profile": fixture.PROFILE, "adapter": adapter, "event_count": len(events),
                    "integer_event_sha256": event_hash},
        "public_data_used": False, "colmap_executed": False, "lm_executed": False,
        "identical": True, "code": code, "runtime": runtime,
        "audit_script_sha256": script_sha256, "audit_helper_sha256": helper_sha256,
        "native_binary_sha256": binary_sha256,
        "timing_scope": "full_association_including_descriptors_components_tracks_and_diagnostics",
        "timing_order": ["exhaustive", "time_index"],
        **result,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-root", type=Path, help="verified D-016 synthetic input only")
    args = parser.parse_args()
    print(json.dumps(compare(fixture_root=args.fixture_root), sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
