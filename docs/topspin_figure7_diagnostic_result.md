# TOPSPIN Fig. 7 scene: terminal result

On 2026-12-02, the 4070PC ran the complete official
`hubble-diagonal-fast` archive (59.992 s, 20,674,726 events) once under the
[fixed, independently reviewed diagnostic](topspin_figure7_diagnostic.md).
The numerical method and settings were unchanged. It completed input and
front-end processing, but **did not reconstruct the scene**. The pinned
COLMAP run had no geometrically verified inliers (`no_verified_pairs`).
The scene result is terminal, and is separate from both the prior fixed
3 scenes and the complete 72-scene dataset.

| Diagnostic | Result |
|---|---:|
| Detected eFAST corner events | 1,079,393 |
| Corner events after the Eq. (2) spatio-temporal density filter | 440,151 |
| HDBSCAN clusters / corner events labelled noise | 1,792 / 41,737 |
| Associated tracks | 1,291 |
| Logical 30 ms windows / associated observations | 1,998 / 12,910 |
| Associated observations per window (median / p95 / maximum) | 6 / 10 / 13 |
| Candidate image pairs with at least one shared track | 137,817 |
| Shared track rows (total / median per positive pair / maximum per pair) | 226,275 / 1 / 12 |
| Geometrically verified inlier rows | 0 |
| Longest archived track (first-to-last event age / occupied windows) | 7.606 s / 255 |
| Median track age | 0.148 s |

The observations-per-window limit localises the failure further: **none** of
the 1,998 windows contains even 15 observations, let alone 25. Thus changing
the cross-window assignments *alone*, while preserving observations in
each window, cannot produce a pair sharing 15 tracks. Long tracks did
exist, but that does not establish continuous visibility or correct physical
feature identity, and does not increase how many points two windows share.
The saved raw-to-undistorted Eq. (4) audit passed for the 12,910 observations.
This does not prove why our feature counts differ from the authors' setup.
The density filter still retained about 220 corner **events** per logical
window on average over the entire recording, compared with about 6.46
final track **observations** per window. An observation summarises a
track's events within a window; the numbers count different objects and
are not a rejection rate. They point to the grouping and per-window
observation stages as the next place to compare with an author trace,
not to a replacement setting inferred from this run.

[Figure 7](https://arxiv.org/html/2405.06216v1#S7.SS2) shows tracks for one
revolution, whose boundaries were not specified. This test used the whole
recording. The paper's 2.39 px value is not an acceptance threshold, and
cannot be compared to this failed reconstruction. There is no orbit
optimisation residual or authenticated rotation/axis/shape accuracy result.
The test neither reproduces nor refutes the paper's quantitative result.

## Execution and evidence

- Approved execution revision: `e13b83a691bd5a42e1f1b57ef5d1b4992c483489`.
  Image: `sha256:84159f3fdbfb9c5330e87f70a68b03df8ff58077aca071cd0420f7f8f6b11436`.
  Archive SHA-256: `78ebe41ea48f9a164529e4cf9057e6b944f92285c4f7a1a165f1f3a178d0439e`.
- Same-image tests: 362 passed, 1 non-Linux guard skipped. JUnit SHA-256:
  `f1e28d3c30ce29524abfbccb534faad11228b7eebf5f6d9c1afdf8a0ef0ef03c`.
  JUnit completed at 08:43:04.893 JST.
- [Synthetic D-016 comparison](../artifacts/gate_e/figure7_diagnostic_synthetic_20261202.json):
  exact match across the 28 baseline stage outputs and the same detector
  binary (the new sidecar additionally archives Eq. (4) audit observations).
  The receipt was written at 08:49:00.225 JST, before the public attempt
  record at 08:49:00.574 JST.
- The public worker elapsed time was 41.36 s; peak cgroup use was 3.10 GiB
  including cache. No OOM, timeout or retry. Its process returned zero
  after saving the **failed method result**, not a successful
  reconstruction. The supervisor confirmed removal, terminal artifacts
  were written by 08:49:43.856 JST, and an independent Docker check found no
  containers of the run image or TOPSPIN attempts. The screen session exited.

| Evidence | SHA-256 |
|---|---|
| 4070PC summary (original) | `0bd80f78012312cdc42c2b09c6819eb88dafaa23a40f9c454e4f8e38594b66d0` |
| 4070PC ledger (original) | `c88c3b06974f79cf191b9392dbdcba6ce6a6f5e50da8af7bf7cba15097f6a3ae` |
| [Verified terminal report](../artifacts/gate_e/figure7_diagnostic_terminal_20261202.json) | `3170847f730d6e8e2fa4cef3f54979d81b65454519441d1ac0927a6d97e46e2a` |
| [Same-definition shared-track audit](../artifacts/gate_e/figure7_diagnostic_shared_tracks_20261202.json) | `954a437ba9d1c90360ffad48cfcde0beea6af832998529776a4a4c32bfda47fd` |
| [Synthetic exact comparison](../artifacts/gate_e/figure7_diagnostic_synthetic_20261202.json) | `62747f239994c49a9b57efee35c6e0f9f97ebd006007f59ce3666164808b15ed` |

## Reproduction boundary

No same-condition retries, threshold changes, Fig. 11 scenes or full
dataset run were launched. The most informative missing author artifact
would be the original ETC pre-mapper COLMAP database for this scene, with
the input interval/window-to-timestamp mapping and the exact
COLMAP invocation/version. It would distinguish a discrepancy in the
front-end observations/associations from different mapper setup. A final
point cloud or approximate speed labels would not make that comparison
possible. Even the author's per-window keypoint counts would test whether
the point-count limit already differs before pair matching. If the original
source becomes available, prefer it as the reference for any subsequent
port changes.

Claude Code reviewed the terminal evidence commit
`51fe49df1eff25c5eb6b7b1f7576bb57a165e575`: it independently checked the
three published JSON hashes, their reported bindings, the test-to-run
ordering, and the support-count interpretation. The original ledger and
summary remain on the 4070PC and were hashed there by Codex, not separately
read by Claude Code. The review's only required correction was to describe
the Eq. (2) filter as spatio-temporal; no code or run output changed.
