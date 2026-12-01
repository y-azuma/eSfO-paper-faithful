# TOPSPIN diagnostic execution (Gate E)

Implementation draft. This document is not approval to run TOPSPIN. The
launcher refuses public execution until both reviews are recorded in a
committed Gate D authorization. The three-scene review and the all-72
evaluation have separate scopes; a second authorization binds the reviewed
three-scene summary before the full scope can run.

## Inputs and interpretation

Use the complete, losslessly converted scenes of
[TOPSPIN v1](https://zenodo.org/records/10884694), by Ethan Elms, Yasir Latif,
Tae Ha Park, and Tat-Jun Chin, licensed CC BY 4.0. Mount both the original
archive cache and its `raw_paper_verified` conversion read-only. The input
validator checks the official 72-file archive inventory, target archive
checksum and size, and each converted file's audit and checksum, then loads
`events.npz` without reordering, truncation, or pickle. The local conversion
audit is required; this launcher does not re-convert the original CSVs.

The three rows are fixed before observing results: `camera-diagonal-slow`,
`hubble-perpendicular-med`, and `tdrs-sideon-fast`. Use the existing method
settings and full scene only. Do not retry a failure or select a different
slice. The exact observation, lens correction, solver and interpretation
choices remain documented in [the traceability matrix](traceability_matrix.md).

## One bounded scene at a time

On the 4070PC the worker is CPU-only. Build the worker from a clean checkout
and the exact existing pinned COLMAP sidecar image. The separate build
stage uses the checksum-pinned official Python 3.10.14 source and frozen
Python dependencies; it does not replace the runtime's COLMAP binary or
shared libraries.

```bash
revision="$(git rev-parse HEAD)"
source_id="$(.venv/bin/python -c 'from esfo.provenance import source_tree_hash; print(source_tree_hash("."))')"
test -z "$(git status --porcelain)" || exit 1
test "$(docker image inspect -f '{{.Id}}' esfo-colmap:3.9.1-cpu)" = \
  sha256:05e37ea64e73868a25ee09c32f61e060ab2ba3c51f283a01913f5bec3c10ef49 || exit 1
git archive "$revision" | docker build --file containers/topspin-cpu/Dockerfile \
  --build-arg "ESFO_GIT_REVISION=$revision" --build-arg "ESFO_SOURCE_SHA256=$source_id" \
  --tag "esfo-topspin-cpu:${revision:0:12}" -
image_id="$(docker image inspect -f '{{.Id}}' "esfo-topspin-cpu:${revision:0:12}")"
```

After the review is recorded and the image passes the synthetic preflight:

```bash
.venv/bin/python scripts/run_topspin.py run --scope review \
  --raw-root /home/azumayudai/Desktop/ws_snn/datasets/TOPSPIN_v1/raw_paper_verified \
  --archive-root /home/azumayudai/Desktop/ws_snn/datasets/TOPSPIN_v1/archives \
  --run-root runs/topspin/review-v1 --image-id "$image_id"
.venv/bin/python scripts/run_topspin.py report --run-root runs/topspin/review-v1
```

Python, HDBSCAN and COLMAP run in the same Linux cgroup, with 26 GiB total
memory, no swap, and a 24-hour wall-time limit. The container has no network
or Docker socket and writes only to its attempt directory and temporary
filesystem. The supervisor records Docker/OOM/timeout evidence and removes
only the exact owned container. The cgroup peak includes accounted page
cache; it is not the process-tree RSS reported by Gate D. Neither the
launcher nor the supervisor relaunches a terminal or ambiguous attempt.
The worker's checkpoint logic verifies fully committed stage identities;
the batch controller resumes only by continuing with not-yet-attempted
scenes. An interrupted active attempt needs investigation before proceeding.

## Reading results

Keep the denominator fixed at 3 for the diagnostic review or 72 for the full
scope, including method, validation, timeout, and OOM failures. Use the
last completed stage and first failure for each scene. Per-scene sparse
point and orbit NPZ outputs use SfM's arbitrary scale and frame. The raw
FFT estimate and the optimized signed frequency are recorded separately.
Speed-label statistics are consistency diagnostics, not accuracy.

For Fig. 10-style diagnostics, the worker distinguishes (1) the orbit's
own pre/post optimization report, and (2) actual COLMAP vs. optimized eSfO
on the same retained, bijectively mapped Eq. (4) observations. The latter
is an exploratory, documented common denominator, not a claim to know the
paper's unpublished aggregation. Track ages are the first-to-last
associated-corner spans, not verified continuous visibility. No numeric
frequency MAE/RMSE, axis error or CAD error in mm is produced without
authenticated ground truth. Do not count internal reprojection residuals as
external accuracy.
