# TOPSPIN: paper-named Fig. 7 scene diagnostic

## Fixed scope (before execution)

[eSfO §7.2 / Fig. 7](https://arxiv.org/html/2405.06216v1#S7.SS2) names
`hubble-diagonal-fast` for its illustration of the ten longest ETC and HASTE
tracks over one revolution. Use this pre-selected scene to check whether the
public recording supports tracking, geometric verification and reconstruction
with our frozen implementation. It is an author-illustrated **tracking** case,
not a guarantee of end-to-end success for our test interval. The paper also
reports an ETC COLMAP reprojection result in the same section; its aggregation
and the plotted revolution boundaries are not specified sufficiently for a
numerical comparison with this diagnostic.

- Input: [Zenodo TOPSPIN v1, record 10884694](https://zenodo.org/records/10884694),
  archive `hubble-diagonal-fast.tar.gz` (official MD5
  `f12bf4d8ad55835bb0317e1b683cc330`). The existing acquisition audit binds it
  to the lossless event conversion and original calibration. Process the
  complete recording, with no guessed time crop, pixel ROI, or reference labels.
- Method: unchanged accelerated frozen worker, interpretation and parameters.
  Use the same 4070PC, CPU-only, 26 GiB without swap, 24-hour scene limit,
  read-only input mounts, and pinned COLMAP parent. No algorithm fallback,
  threshold change, or retry. The fixed scope needs its own committed approval;
  it cannot authorise the original three scenes or the full 72.
- Report separately: checkpointed feature and track diagnostics, raw shared
  tracks vs. verified correspondences, whether a COLMAP model and later stages
  are available, the first terminal failure if any, and resource/cleanup status.
  No frequency, axis or shape accuracy without authenticated references;
  any available internal reprojection residual is not external accuracy.
  Report the ten longest tracks descriptively (age, occupied windows, and
  Eq. (4) pixel extents), and use the existing 15/25/50/100-point checks
  as diagnostic reference lines, never to select thresholds. Read the
  observations-per-window distribution and the number of windows reaching
  each fixed support count first, before interpreting overlap or geometry.
- A failure is retained as-is. Do not combine this count with the prior 0/3,
  generalise to the full dataset, or add the Fig. 11 examples or other scenes
  after seeing this one. A failure will localise what this full-recording
  implementation could not do; a success would establish that the same
  executable method can succeed on at least one different scene. Neither
  can confirm or contradict the paper's numerical performance, and 2.39 px
  is not an acceptance threshold. Any future full study has a separate
  authorisation and must evaluate all 72, not substitute this run for one.

The executable launcher accepts an explicit `figure7` scope, an independently
reviewed source revision, a fixed absolute output-root identity, and the pinned
acquisition audit. The 4070PC operation script is
`scripts/run_topspin_figure7_once.sh`; it verifies the candidate image with the
test suite and the archived distorted synthetic reference before mounting
public data. The batch output and monitor logs are separate. The saved-artifact
report is read-only and has its own schema.

## Execution review (before public input)

Codex and Claude Code reviewed `5be691242deb5cd5f58693709b45ff9cbbb56a14`
for this one diagnostic only. The approval is recorded separately under
`artifacts/gate_e/figure7_authorization.json`. Claude Code independently
checked the unchanged worker/container source, 14 scope tests, and the
Linux suite (360 passed, 3 opt-in/platform skips), and required the final
4070PC image tests and D-016 exact synthetic comparison before public
execution. The acquisition audit includes the named scene and is byte-equal
to the audit used in the accelerated review, as checked against its ledger.
Nothing in this approval changes the authority of the existing review or
full-dataset scopes.
