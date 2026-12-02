"""Read-only host gate for the Fig. 7 millisecond condition (standard library only)."""
import argparse
import hashlib
import json
from pathlib import Path
import re


# Committed archived observation results: figure7_diagnostic_terminal_20261202
# and reproduction_v1_fig7_prematch_probe. These constants precede this assay.
SCENE = "hubble-diagonal-fast"
FRONT = {
    "schema": "esfo-fig7-metric-frontend-v1", "scene": SCENE, "unit": "ms",
    "metric_units_per_us": 0.001, "whole_sequence": True,
    "archived_ms_arrays_exact": True, "event_count": 20674726, "corner_count": 1079393,
    "density_kept_corner_count": 440151, "hdbscan_noise_count": 41737,
    "cluster_count": 1792, "track_count": 1291, "logical_window_count": 1998,
    "observation_count": 12910, "windows_reduced": 307, "max_reduction": 3,
    "before_track_merge_hdbscan_clusters": {
        "total": 13249, "median": 7.0, "p95": 10.0, "max": 14,
        "windows_ge_15": 0, "windows_ge_25": 0,
    },
    "after_track_merge_observations": {
        "total": 12910, "median": 6.0, "p95": 10.0, "max": 13,
        "windows_ge_15": 0, "windows_ge_25": 0,
    },
}
BACK = {
    "schema": "esfo-fig7-metric-backend-v1", "scene": SCENE, "status": "failed",
    "first_failure": {"stage": "colmap", "code": "colmap_method_failure",
                      "detail_code": "no_verified_pairs"},
    "orbit_accepted": False, "frontend_support_limit": None, "pair_stats_limitation": None,
    "expected_raw_correspondence_rows_from_track_membership": 226275,
    "pair_stats": {
        "raw": {"recorded_pairs": 137817, "positive_pairs": 137817, "total_rows": 226275,
                "max_rows_per_pair": 12, "pairs_ge15": 0, "pairs_ge25": 0},
        # Empty verification records exist for every imported pair. Missing
        # verifier output is not a successful baseline reproduction.
        "verified": {"recorded_pairs": 137817, "positive_pairs": 0, "total_rows": 0,
                     "max_rows_per_pair": 0, "pairs_ge15": 0, "pairs_ge25": 0},
        "raw_pairs_missing_geometry_record": 0, "unexpected_geometry_pairs": 0,
    },
}


def _subset(got, expected, path):
    if type(expected) is dict:
        if type(got) is not dict:
            raise ValueError(f"{path}: expected an object")
        for key, value in expected.items():
            if key not in got:
                raise ValueError(f"{path}.{key}: missing")
            _subset(got[key], value, f"{path}.{key}")
    elif type(expected) is not type(got) or expected != got:
        raise ValueError(f"{path}: expected {expected!r}, got {got!r}")


def check(arm_root):
    front = json.loads((arm_root / "frontend/summary.json").read_text(encoding="utf-8"))
    back = json.loads((arm_root / "backend/backend_summary.json").read_text(encoding="utf-8"))
    _subset(front, FRONT, "frontend")
    _subset(back, BACK, "backend")
    payload = json.dumps(front, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    for digest in (front["input_identity_sha256"], front["artifacts"]["views"]["sha256"]):
        if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError("frontend identity is missing or malformed")
    _subset(back["frontend_identity"], {
        "input_identity_sha256": front["input_identity_sha256"], "unit": "ms",
        "metric_units_per_us": 0.001, "summary_sha256": hashlib.sha256(payload.encode()).hexdigest(),
        "views_sha256": front["artifacts"]["views"]["sha256"],
    }, "backend.frontend_identity")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm_root", type=Path)
    args = parser.parse_args()
    try:
        check(args.arm_root)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Fig. 7 millisecond control not established: {error}\n")
    print("Fig. 7 millisecond control: exact archived arrays and terminal support counts verified")


if __name__ == "__main__":
    main()
