# Original TOPSPIN Gate E diagnostic: interim audit

Snapshot: 2026-12-01 15:21 JST. This is partial, not terminal Gate E
evidence. The launch revision is `1a5c0a27a08dbe969a119ce772c6011c3ec0851e`
(source `51d585b570090e405ee8e556c6f131510fc6aeaa67adbac139d29e2df70fa6fa`).
Its preregistered denominator is three: two failed, zero completed, and
one running. Keep this report and the eventual terminal summary separate
from any later accelerated-executable run.

## Failure evidence from the original run

| Scene | Status at snapshot | Logical views / total observations | Raw pair count / correspondence rows | Maximum raw rows per pair | Verified inlier rows | Wall time |
|---|---|---:|---:|---:|---:|---:|
| `camera-diagonal-slow` | COLMAP mapper exit 1 | 1,998 / 9,337 | 36,835 / 52,048 | 13 | 0 | 4,516.04 s |
| `hubble-perpendicular-med` | COLMAP mapper exit 1 | 1,998 / 7,331 | 1,989,150 / 2,041,224 | 6 | 0 | 3,395.99 s |
| `tdrs-sideon-fast` | Front end running | Unavailable | Unavailable | Unavailable | Unavailable | Unavailable |

The raw match text and read-only SQLite counts agreed. All geometries
returned zero inlier rows and a degenerate label in the two failed scenes.
The configured minimum of 15 inliers comes from the pinned
[COLMAP two-view defaults](https://github.com/colmap/colmap/blob/e99036415ec0cf0f75c1d0b8d60fdd91af0d6c68/src/colmap/estimators/two_view_geometry.h#L38-L42),
not a claim about an unstated author setting in [eSfO Sec. 5.1](https://arxiv.org/html/2405.06216v1#S5.SS1).
No pair had enough raw correspondences to meet this minimum. Both mapper
logs say there were no images with matches suitable for reconstruction.
The first-failure code in the original ledger is `colmap_execution_failure`
because the worker reached the nonzero-exit path before reading the
geometric-validation outcome. Retain that code; the correspondence deficit
is a separate forensic explanation from the failed stage's saved files, not
a reclassification or a new successful checkpoint.

Hubble's longest observed track ID spans 1,995 windows and contributes
1,989,015 raw rows (97.44%). That explains how a large number of image
pairs can still have only a few distinct corresponding features per pair.
Its identity or correctness as a physical feature has not been verified.
These two run outcomes establish neither the authors' undisclosed
COLMAP configuration nor a reason to change thresholds or tracking.

## Reporting and next gate

The [machine-readable snapshot](../artifacts/gate_e/original_review_partial_20261201.json)
revalidates the original ledger, summary, checkpoint chains and the two
available track-age artifacts. It contains no local paths and is marked
`partial: true`. The verified median track age was 0.0881 s across 1,872
tracks for Camera and 0.1303 s across 647 tracks for Hubble. These are
descriptive statistics, not ground-truth trajectory accuracy.

On a checkout with the reporting script, point
`python -m scripts.report_topspin_review --run-root <original review-v1 path>`
at the existing result directory. The default refuses unfinished batches;
`--allow-partial` explicitly permits a checkpoint-verified interim snapshot.
The reporter never launches, resumes or modifies an attempt.

The terminal reporter also includes hash-verified counts from each completed
front-end checkpoint (including clusters, tracks, merged tracks and overlap),
and hashes the saved COLMAP import text and database before and after checking
their correspondence rows and geometric inliers. Files preserved from a
failed stage are marked `forensic_uncheckpointed_saved_artifacts`, not stage
outputs. A missing, partial or invalid file is never counted as zero inliers.
The linked interim snapshot remains unchanged and predates these fields.

Summarize each completed front end's checkpoint-verified track ages even
if the back end failed. They are first-to-last associated-event spans,
not verified uninterrupted tracking. Compare COLMAP and periodic-orbit
residuals only on the same saved observation keys, and only for a valid
final result. For a failed scene, point-cloud and final orbit metrics
remain unavailable. Numeric frequency, axis and metric CAD errors still
require authenticated ground truth; no speed-label proxy is treated as
accuracy.

Finish the original one-attempt diagnostic without modifying it. Submit
its terminal summary and hash for independent review before any full run.
Accelerated workers require a separate explicit authorization at their
exact reviewed revision and cannot inherit this run's terminal hash. Any
additional public run must have a stated purpose, fixed scope and separate
denominator; no selecting a favourable attempt, tuning from failures,
or changing resource guards. No new public run is authorized by this note.
