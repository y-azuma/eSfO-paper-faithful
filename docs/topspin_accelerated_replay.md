# Fixed TOPSPIN accelerated cross-revision check

User-requested on 2026-12-02. Claude Code reviewed the original terminal
evidence and explicitly approved a single **separate** checkout-bound
diagnostic of `49b4aac` on the 4070PC. This repeats the previously fixed
`camera-diagonal-slow`, `hubble-perpendicular-med`, and `tdrs-sideon-fast`
complete inputs in that order, each exactly once in `review-v2-accelerated`.
The purpose is real-input equivalence and observed time, not performance
tuning. Keep the 26 GiB/no-swap/24 h-per-scene limits and all mathematical,
matching, verification, and optimizer choices unchanged. The original 0/3
stays distinct and its files are read-only. No 72-scene run, threshold sweep,
automatic retry, or third attempt is authorized.

Before opening public inputs, verify the new image's immutable ID, the
fixed parent, exact approval revision/source labels, and the expected Cython
detector identity. Run the full test suite inside that image, explicitly
checking native/association/coordinate-audit/worker tests were not skipped.
Use the same scene supervisor and image for a fresh synthetic D-016 attempt;
require exact comparison against the archived Python baseline, including its
known semantic input hash, prior stage outputs, and actual COLMAP matches and
models. Keep all verification output outside the new public run root. A
failed preflight stops the launch.

Predeclared comparisons for each of the three cases:

- Match immutable input archive and converted events/calibration/metadata
  identities and the event count. Compare all available front-end diagnostic
  counts, packed corrected-view offsets, track IDs, and pixel coordinates,
  and track-age arrays bit for bit. Compare input `all_pairs.txt` byte for
  byte and hash the decoded, key-ordered `cameras`, `images`, `keypoints`
  and `matches` tables. Physical SQLite/NPZ container encoding is not the
  semantic comparison.
- Compare `two_view_geometries` per-pair configuration and row counts,
  include the histograms and totals, and record mapper exit/reason and
  sparse-model presence. If only geometry differs on identical inputs,
  pinned COLMAP multithreaded RANSAC scheduling is a possible explanation,
  not a diagnosis or reason for another run. Any missing proof is explicit.
- Expected label differences, conditional on the same observed failures:
  Camera/Hubble `colmap_execution_failure:RuntimeError` →
  `colmap_method_failure:no_verified_pairs`, and TDRS
  `colmap_execution_failure:RuntimeError` →
  `colmap_execution_failure:ColmapCommandExit`. Record and investigate any
  other difference, including a newly reconstructed scene. No model or
  scoring changes are made to obtain agreement. Record per-scene elapsed
  seconds and cgroup peak for each single run (descriptive, not a general
  benchmark). Track and paired residual outputs are not ground-truth accuracy.

The detached supervisor is observed throughout, with per-scene stage
transitions. At terminal, verify every owned container was removed before
automatically generating the strict same-image audit and read-only
comparison. A normal method failure stays in the denominator. OOM, timeout,
or infrastructure failures are classified and do not trigger a new attempt.
If integrity, cleanup or equivalence cannot be verified, retain the evidence
without treating it as permission for any further public execution. Submit
the terminal summary hash, comparison, and preflight record back to Claude
Code for review.
