"""Run the predeclared, truth-labelled, two-arm eSfO Eq. (2) diagnostic."""

from __future__ import annotations

import argparse
from dataclasses import replace
from hashlib import sha256
import importlib.metadata
import json
import math
from pathlib import Path
import platform

import numpy as np

from esfo.config import REFERENCE_FRONTEND, reference_mismatches
from esfo.data import EventSequence
from esfo.efast import CIRCLE3, CIRCLE4, native_available
from esfo.experimental import run_frontend_raw_sensitivity
from esfo.frontend import run_frontend_raw


def render_events():
    """Return ordered raw sensor events and isolated truth for their centers."""
    rng = np.random.default_rng(20261203)
    # (projected rotation center x,y, horizontal/vertical radii, phase).
    # The first two traces coincide in x and pass in opposite y directions.
    paths = [(38, 27, 17, 8, 0), (38, 27, 17, -8, 0),
             (90, 22, 12, 6, .65), (72, 35, 15, 6, 2.4),
             (25, 55, 13, 6, 1.1), (51, 58, 12, 8, 2.8),
             (83, 61, 13, 6, 1.8), (107, 43, 8, 11, 2.0),
             (27, 77, 14, 6, 3.4), (54, 78, 12, 7, 4.2),
             (85, 79, 16, 6, 4.7), (110, 73, 9, 8, 5.4)]
    rows = []
    for k in range(600):
        theta = 2 * math.pi * k / 600
        for j, (cx, cy, rx, ry, phase) in enumerate(paths):
            if j in (1, 4, 7, 10) and 240 <= k < 360:
                continue
            x = round(cx + rx * math.cos(theta + phase))
            y = round(cy + ry * math.sin(theta + phase))
            base = 2000*k + 80*j
            p = ((k//12) + j) % 2
            start = j / 12 + k / 600
            # Label *only* center events (not eFAST ring support).
            for circle, length, delta in [(CIRCLE3, 4, 0), (CIRCLE4, 5, 8)]:
                offset = int(start * len(circle))
                for i in range(length):
                    dx, dy = circle[(offset + i) % len(circle)]
                    rows.append((base+delta+i, x+dx, y+dy, p, -1))
            rows.append((base+20, x, y, p, j))
        # Same-polarity raw clutter near several landmark paths: edge-only
        # events must not count as known landmark centers in scoring.
        for j, (cx, cy) in enumerate([(37, 27), (73, 34), (85, 60)]):
            for dy in range(-9, 10):
                rows.append((2000*k + 1080 + j*20 + dy+9,
                             cx + round(4*math.sin(theta+.5*j)), cy+dy,
                             ((k//12) + j) % 2, -1))
        for i in range(8):
            rows.append((2000*k+1500+i, int(rng.integers(128)),
                         int(rng.integers(96)), int(rng.integers(2)), -1))
    table = np.asarray(sorted(rows, key=lambda row: row[0]), dtype=np.int64)
    seq = EventSequence.from_arrays(*table[:, :4].T, width=128, height=96)
    return seq, table[:, 4], len(paths)


def fraction(num, den):
    return float(num / den) if den else None


def identities(assignments, truth, n_ids):
    rows = {}
    for track_id, indices in assignments:
        ids = truth[indices]
        counts = np.bincount(ids[ids >= 0], minlength=n_ids)
        if counts.sum():
            rows[str(track_id)] = counts.tolist()
    matrix = np.array(list(rows.values()), dtype=np.int64).reshape((-1, n_ids))
    per_landmark = (matrix > 0).sum(axis=0)
    assigned = int(matrix.sum())
    represented = int(np.count_nonzero(per_landmark))
    mixed = int(np.count_nonzero((matrix > 0).sum(axis=1) > 1))
    split = int(np.count_nonzero(per_landmark > 1))
    minority = int(assigned - matrix.max(axis=1).sum()) if len(rows) else 0
    return dict(represented_ids=represented, missing_ids=np.flatnonzero(per_landmark == 0).tolist(),
                assigned_centers=assigned, tracks_with_centers=len(rows), mixed_tracks=mixed,
                mixed_per_scored_track=fraction(mixed, len(rows)), split_ids=split,
                split_per_represented_id=fraction(split, represented),
                minority_centers=minority, minority_per_assigned_center=fraction(minority, assigned),
                tracks_per_id=per_landmark.tolist(), centers_by_track_then_physical_id=rows)


def measure(events, truth, n_ids, result):
    centers = int(np.count_nonzero(truth >= 0))
    detected = int(np.count_nonzero(truth[result.corner_mask] >= 0))
    kept = int(np.count_nonzero(truth[result.density.kept_indices] >= 0))
    ids = identities(((t.track_id, t.source_indices) for t in result.association.tracks),
                     truth, n_ids)
    n_windows = max(0, int(events.to_relative_ms().duration_ms // REFERENCE_FRONTEND.track_window_ms) - 1)
    supports = np.bincount([o.window_index - 1 for o in result.observations],
                           minlength=n_windows)
    return dict(efast=int(result.corner_mask.sum()),
                mask_sha256=sha256(result.corner_mask.tobytes()).hexdigest(),
                kept=int(len(result.density.kept_indices)), clusters=len(result.clustering.clusters),
                tracks=len(result.association.tracks), emitted_centers=centers,
                detected_centers=detected, kept_centers=kept,
                kept_per_emitted_center=fraction(kept, centers),
                kept_per_detected_center=fraction(kept, detected),
                assigned_per_emitted_center=fraction(ids["assigned_centers"], centers),
                assigned_per_detected_center=fraction(ids["assigned_centers"], detected),
                observation_support_per_window=supports.tolist(),
                max_observation_support=int(supports.max()) if len(supports) else None,
                median_observation_support=float(np.median(supports)) if len(supports) else None,
                **ids)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error(f"refusing to replace {args.out}")
    cfg = replace(REFERENCE_FRONTEND, density_neighbors="corner_events")
    events, truth, n_ids = render_events()
    raw = run_frontend_raw(events)
    alternate = run_frontend_raw_sensitivity(events, cfg).result
    if not np.array_equal(raw.corner_mask, alternate.corner_mask):
        raise RuntimeError("eFAST control did not match")
    def fingerprint(*arrays):
        return sha256(np.stack(arrays, axis=1).astype("<i8", copy=False).tobytes()).hexdigest()
    root = Path(__file__).resolve().parent.parent
    summary = dict(scope="single synthetic diagnostic; labels withheld from estimator",
                   method_sha={k: sha256((root/k).read_bytes()).hexdigest() for k in
                               ["esfo/config.py", "esfo/frontend.py", "esfo/efast.py",
                                "esfo/tracks.py", "esfo/experimental.py",
                                "docs/eq2_neighbor_synthetic_protocol.md",
                                "scripts/eq2_neighbors_synthetic.py"]},
                   python=platform.python_version(), host=platform.system(),
                   packages={k: importlib.metadata.version(k) for k in
                             ["numpy", "scipy", "hdbscan", "scikit-learn"]},
                   native_efast=native_available(), seed=20261203, physical_ids=n_ids,
                   n_events=len(events.t_us),
                   input_sha256=fingerprint(events.t_us, events.x, events.y, events.p),
                   scoring_truth_sha256=fingerprint(truth), mismatches=reference_mismatches(cfg),
                   raw_events=measure(events, truth, n_ids, raw),
                   corner_events=measure(events, truth, n_ids, alternate))
    with args.out.open("x") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
        f.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
