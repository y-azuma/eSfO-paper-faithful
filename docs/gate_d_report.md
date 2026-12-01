# Gate D integration and resource-evidence report

Status: **Gate D approved; fixed three-scene Gate E review authorized**.
The reviewer accepted N5, N6, the stage/resume design, E1 (distorted
raw-event end-to-end evidence), and E2 (LM termination reporting). The
committed [authorization](../artifacts/gate_d/gate_e_authorization.json)
does not authorize the full 72-scene evaluation.

This report covers only deterministic synthetic evidence. Before the Gate D
decision, no TOPSPIN scene or other public-data result was executed, inspected,
or used to choose a method, threshold, fixture, or acceptance rule.

## Evidence identity

Both candidate raw manifests bind the same clean implementation:

- Git commit: `7688b510d1191d34539ae84cf5a554b4cb1b326f`
- executable source-tree SHA-256:
  `57415ce9cd500ba99c5c37d5b905a4e39f15c93fda01902e884cae3e72d39cac`
- integrated manifest SHA-256:
  `02b0210bbbd649c7d7dbb4a43f39a1f2693e274c5710ba404592783937a1c5ac`
- N6 scale-manifest SHA-256:
  `8a9938d507f7b6cd0bd1583ab7f679dd8bb000b4fd7206fcd229d084f794f86f`

The raw manifests remain on the evidence host because they intentionally
contain absolute paths, commands, logs, and checkpoint identities. The
portable, path-free projection is committed as
[`artifacts/gate_d/evidence_summary.json`](../artifacts/gate_d/evidence_summary.json)
with SHA-256
`bb1cabadcfc89a8ea808d529b891b91e505dd28ed09c96c21e4e685518641649`.
[`scripts/export_gate_d_summary.py`](../scripts/export_gate_d_summary.py)
revalidates both raw contracts before producing that summary; it fails closed
on dirty or mismatched code, fixture drift, stage or resume failure, missing N5
fields, non-positive final depth, N6 scale drift, or sidecar-identity drift.

## Integrated synthetic proof (N5)

The canonical, pre-registered fixture has semantic SHA-256
`499c760fa35a0a1ec00f824065337115eec421f54c8cf144809d47e7fb05566f`,
414,721 raw events, 128 phases, and 120 generated 3-D points. The run used the
actual pinned COLMAP 3.9.1 CPU sidecar, not the fixture-only substitute.

All eight ordinary stages completed in order:

1. input;
2. eFAST/density/HDBSCAN/association front end;
3. COLMAP execution;
4. COLMAP validation;
5. FFT frequency initialization;
6. orbit geometry initialization;
7. direct GTSAM optimization; and
8. scene aggregation.

The first four checkpoints were resumed without callback repetition, then a
fresh in-process context loaded all eight checkpoints without running any
callback. Stage-record hashes, output hashes, and checkpoint hashes were
unchanged. A separate unit test exercises a real interpreter restart. A
separate injected front-end failure stopped at the first failing stage and
produced no later-stage result.

### Required lossless diagnostics

The integrated scene record carries every N5 field. Key values are:

| Section | Result |
|---|---:|
| Raw events / eFAST corners / density-kept corners | 414,721 / 312,312 / 168,960 |
| HDBSCAN clusters / noise events / repeated-label identity | 15,343 / 0 / true |
| Source tracks / Eq. (4) observations | 120 / 13,928 |
| Merged tracks / overlapping source-cluster pairs / overlapping tracks | 120 / 1,338 / 14 |
| Logical / registered / unregistered windows | 126 / 126 / 0 |
| All-pairs image pairs / raw correspondence rows / verified inlier rows | 7,875 / 852,406 / 832,134 |
| Bijectively mapped / split / merged / uninitialized / excluded-union tracks | 106 / 13 / 0 / 1 / 14 |
| Total / registered-window / unregistered-window factors | 12,319 / 12,319 / 0 |
| Factors retained in / absent from selected COLMAP tracks | 12,318 / 1 |
| Missing track-window pairs | 1,037 |
| Initial / final non-positive-depth factors | 0 / 0 |

These counts are observational. They did not filter tracks, factors, windows,
or scenes. Split and merged categories remain independently reported because
their definitions can overlap.

The raw FFT selected bin 1 at `0.2631578947368421 Hz`; the optimized signed
frequency was `0.2604221814027207 Hz`. Primary reprojection RMSE changed from
`13.04051753307362 px` before optimization to `0.4167026021796618 px` after
optimization over the same 12,319 factors. This is synthetic internal
self-consistency, not evidence of TOPSPIN accuracy or paper-level performance.
The fixture was designed to cover one physical rotation with a non-symmetric
point cloud; that construction explains why FFT selected the first positive
bin. It does not verify whether the frozen raw FFT selects a fundamental
versus a harmonic for a symmetric real target. The public runner reports the
selected bin without correcting it.

## Pre-registered scale proof (N6)

The reference host was Linux `6.8.0-151-generic`, a 13th Gen Intel Core
i5-13400F with 10 physical / 16 logical cores and 33,475,547,136 bytes of
RAM (Linux `/proc/meminfo`). Complete Linux process trees were sampled every 10 ms. No external
chunking, subsampling, or approximation was used.

| Scope | Frozen dimensions | Wall time | Peak RSS |
|---|---|---:|---:|
| Whole-stream HDBSCAN 0.8.33 | 168,960 events, 32 clusters, 0 noise | 4.367631840 s | 797,511,680 B (760.57 MiB) |
| Auxiliary all-pairs/raw-SQLite preparation | 128 views, 512 tracks, 8,128 pairs, 4,161,536 rows | 7.639335594 s | 148,557,824 B (141.68 MiB) |
| Actual pinned `matches_importer --match_type raw` | same rows; all 8,128 pairs and 4,161,536 inliers verified | 416.250349991 s | 19,595,264 B (18.69 MiB) |

The auxiliary SQLite measurement does not claim geometric verification. The
third row is the actual immutable COLMAP sidecar run and includes verification;
mapper time is deliberately outside the N6 scope. The pinned sidecar identity
is:

- image ID:
  `sha256:05e37ea64e73868a25ee09c32f61e060ab2ba3c51f283a01913f5bec3c10ef49`;
- COLMAP version: `3.9.1`;
- source revision: `e99036415ec0cf0f75c1d0b8d60fdd91af0d6c68`;
- binary SHA-256:
  `94e23e91028950818ff9fe7fa5b3dbead7bd2e0ba3d3ef165eb533e47e9f846b`.

Scale warning, not a public-runtime prediction: the importer measured about
51.2 ms per verified pair on this specific 512-track-per-pair fixture.
Exactly 60 s gives up to 1,999 logical windows under Eq. (4), or 1,997,001
pairs if all share tracks. At that synthetic rate, verification alone would
take about 28.4 hours, before the mapper; actual pair counts, correspondences
and solver costs differ. The frozen 24 h scene cap remains. A timeout is
reported in the denominator; changing all-pairs matching, time windows, or
scene coverage is a new interpretation, not a recovery action.

## Focused calibration and failure-classification follow-up

The canonical raw-event fixture intentionally uses zero lens distortion. A
separate synthetic run on clean commit `11787abd350fda7cdf99ac96ce2d6ac7b1c492a2`
tests the missing nonzero-distortion composition. The script
[`run_gate_d_distortion.py`](../scripts/run_gate_d_distortion.py) writes and
parses a synthetic `calib.txt`, applies frozen OpenCV inverse distortion to
the distorted Eq. (4)-style observations, and verifies the corrected views
with the same real COLMAP 3.9.1 binary, fixed PINHOLE camera, and raw importer.
It reuses the Gate B synthetic geometry, not a public scene, and does not
replace or modify either canonical fixture. This is focused adapter-to-COLMAP
evidence, not E1's complete raw-event run.

- Maximum difference from the known undistorted pixel: `4.51e-11 px`
  (existing synthetic tolerance: `1e-6 px`).
- 91 raw image pairs / 13,550 raw rows; 66 geometrically verified pairs.
- 12 registered images, 200 reconstructed points, and 200 bijective tracks;
  COLMAP internal reprojection RMSE `1.61e-5 px`.
- Focused raw manifest SHA-256:
  `2b6f2219bb6ea32baa0720b7601c664a13176917fef3eaaf29823b65b929e45c`.

The same follow-up catches the GTSAM 4.2 Python wheel's specific
`RuntimeError` translation of `IndeterminantLinearSystemException` at the
optimization boundary. A regression test triggers the native exception in
a separate underconstrained graph. The reference optimizer, parameters,
observations, and one-attempt policy are unchanged.

## E1 raw distorted synthetic scene on the guarded worker

The separate D-016 fixture ran at clean `48ca751` on the RTX 4070 PC, using
only the CPU. All eight stages passed on 414,721 raw events; the supervisor
reported 664.62 s elapsed, 591,081,472 bytes peak cgroup memory including
accounted page cache, and successful removal of the owned container. The
[portable evidence summary](../artifacts/gate_d/distorted_raw_evidence_summary.json)
records immutable source, image and raw-artifact hashes. Raw artifacts are
retained separately. The fixture uses the production worker/loaders and a
fixture-only CSV adapter, not the official archive identity path.

- The front end produced 14,133 observations in 126 views. A post-run
  comparison with the generator lattice found 9,803 materially corrected
  centres (shift at least 0.05 px); maximum detected shift was 0.5910 px.
- Actual pinned COLMAP registered all 126 views and verified 848,346 inlier
  rows out of 867,472 raw correspondence rows. The orbit had 12,524 factors
  and zero final non-positive depths.
- Default LM returned after 3 iterations below both bounds. Internal
  orbit RMSE fell from 13.3420 to 0.4154 px on the same factors. On the
  separate 12,523-observation matched COLMAP subset, COLMAP and fitted
  orbit RMSE were 0.4058 and 0.4110 px, respectively. Neither comparison
  measures public-data accuracy or establishes the paper's performance.

The [read-only E1-a audit](../scripts/audit_topspin_distorted_fixture.py)
rechecked the original immutable worker outputs without running COLMAP or
LM again. Its [path-free output](../artifacts/gate_d/distorted_coordinate_audit.json)
binds the checked artifacts to their stage hashes. It classified all 14,133
keypoints: 13,185 corrected-lattice-only, 0 raw-only, 0 both, 948 neither
(not attributable to this lattice oracle). Zero matched raw lattice points
with shift at least 0.05 px. All 14,133 SQLite rows matched the float32
serialization of corrected views. All 12,523 persisted matched optimization
measurements agreed exactly with the views. Reconstruction of the graph
bindings without another LM call matched all 12,524 factors, including one
without a separately persisted optimization observation. The latter is
graph-replay evidence, not a directly archived measurement of that factor.

## Review disposition

Claude Code independently checked the review branch at `a613945`, confirmed
218 unit tests and the earlier source/implementation checks, and accepted
the synthetic N6 measurements as supplied without claiming to have
recomputed the raw manifests. The focused review of `48ca751` approved E2
and requested the E1-a post-run negative control above before approving
Gate D. The reviewer also verified that an otherwise valid COLMAP
execution without a model (e.g. too few verified tracks for initialization)
must be reported as a method failure, not a validator failure.

The final independent review of `fcd939741d430e25d1874c3aafded937519f425d`
verified both evidence hashes, passed 288 tests (3 skipped), and independently
reproduced the synthetic front-end counts and the 948 unmatched keypoints
without re-running COLMAP or LM. Of those 948, 729 were noninteger Eq. (4)
means and 219 were integer means outside the corresponding generator lattice.
The reviewer approved E1, E2, and Gate D, with no blockers for the fixed
three-scene review. The reviewed source and solver parameters remain unchanged.
The baselined worker preserves corrected Eq. (4) coordinates, not the raw
means; exporting the raw means for public-data post-run checks is a separate
non-blocking audit follow-up, not evidence already collected by this worker.

Regardless of approval, synthetic success does not establish public-data
performance. A later public run must retain every failure in its denominator,
must not change the frozen interpretation from observed TOPSPIN behavior, and
must label unavailable ground-truth metrics as unavailable.
