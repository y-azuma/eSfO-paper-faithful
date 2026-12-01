# Sections 7.2, Tables 3–4: source-only reproducibility audit

This is a separate benchmark from spin reconstruction on TOPSPIN. No new
dataset was downloaded or run for this audit. The TOPSPIN front-end age
report is not a replacement for this ground-truth-pose benchmark.

## Recoverable protocol

- [eSfO v1 §7.2 and Tables 3–4](https://arxiv.org/html/2405.06216v1#S7.SS2)
  use the Event-Camera Dataset and report `shapes`, `poster`, and `boxes`.
  They triangulate features from the ground-truth camera poses, then
  project back to the tracked image observations. They report track-level
  reprojection RMSE summaries and track-age summaries at 7, 5 and 3 px
  outlier thresholds.
- The cited [eCDT §IV-A and §IV-C](https://arxiv.org/html/2207.09108#S4)
  evaluates those three scenes under `6dof`, `rotation`, and `translation`;
  those nine sequences are a grounded candidate inventory, not proof of
  the exact eSfO time slices or pooling. The cited protocol estimates points
  from known camera poses, not from TOPSPIN's unknown motion or COLMAP poses.
- The [official dataset](https://www.ifi.uzh.ch/en/rpg/software_datasets/davis_datasets.html)
  provides the named sequence assets with events, camera calibration and
  ground-truth camera trajectory. This makes an explicitly specified new
  benchmark possible, without fabricating poses from visual tracks.

## Still ambiguous for exact numeric replication

The source passages do not fix the exact input time spans, event/track
entry and exit rules, pose interpolation used at observation timestamps,
triangulation solver or degeneracy policy, outlier-filter and re-fit
order, or motion-by-motion versus pooled weighting. The eCDT printed
Eq. (10) has `sqrt(sum(d²))/N`, whereas the term RMSE usually means
`sqrt(sum(d²)/N)`. They differ by a factor of `sqrt(N)`; the printed
equation does not verify which computation generated either paper's
table. No choice is made here based on matching a reported value.

eSfO quotes eCDT results from eCDT and initializes its HASTE comparison with
its own detections. eSfO refers to the original Metavision weights without an
exact model identity. A numerical comparison must distinguish transcribed
values from re-run baselines, and must not silently replace the baselines or
infer unseen protocol settings from their scores. See also
[source availability](source_audit.md#public-artifacts).

Status: **Ambiguous protocol; numeric reproduction not claimed**. Any
future independent evaluation must preregister all sequence spans, pose
alignment, metric definition, filters and denominators with a reviewer.
