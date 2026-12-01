# Accelerated fixed-three TOPSPIN diagnostic: terminal

The authorized image and checkout ran the same three complete scenes once
on the 4070PC on 2026-12-02, with no threshold change and no public retry.
Public launch was 02:21:28 JST; the final scene had finished by 02:24:21.
The wrapper collected strict terminal evidence immediately afterward;
all three scene containers and the read-only audit container were removed.
The original run remains unchanged.

| Scene | Original wall time | Accelerated wall time | Verified inlier rows | Reconstruction |
|---|---:|---:|---:|---|
| Camera slow | 75 m 16 s | 22.75 s | 0 | No geometrically usable pair |
| Hubble medium | 56 m 36 s | 61.75 s | 0 | No geometrically usable pair |
| TDRS fast | 4 h 46 m 9 s | 87.19 s | 185 across 12 image pairs | No initial pair |
| **Sum** | **6 h 58 m 1 s** | **2 m 51.69 s** | — | **0/3 in both runs** |

This is a descriptive 146.08-fold wall-time ratio for these three attempts
on this host, excluding build, preflight, and terminal audit. It does not
establish a general benchmark speedup or a change in accuracy. No OOM or
timeout was observed; cgroup peaks including cache were 1.78, 1.36, and
6.83 GiB in the accelerated run. Neither version reached final frequency
or 3D estimation on these cases. No ground-truth metrics were computed.

The [exact comparison](../artifacts/gate_e/accelerated_review_comparison_20261202.json)
verified for each case: immutable original archive and converted inputs,
front-end diagnostic counts, corrected-view and track-age array bits,
input pairs, decoded COLMAP input tables, and per-image-pair geometry
configurations/inlier counts. Mapper exits and observed reasons matched.
TDRS had eight 15-inlier pairs, three 16-inlier pairs, and one 17-inlier pair
in both versions. Those counts do not meet the 25-inlier floor after the
pinned mapper's last relaxation. COLMAP classifications in the new run
changed only as preregistered. The same-image Eq. (4) coordinate audit
reported equality for all three new archives.

The [strict scene report](../artifacts/gate_e/accelerated_review_terminal_20261202.json)
binds the unchanged v2 terminal summary
`326a439c194a825c8e59257d7030a92c8f0157c611c336d6751d178e358b2a41`
and ledger
`63e78ceb3895480c974f297d97f9e158fddb43fe007e43cb9da07eca965853b7`.
The [monitor's initial receipt](../artifacts/gate_e/accelerated_review_monitor_20261202.json)
reports an inconclusive comparison because its exit parser did not
recognize the exact new `no_verified_pairs:` diagnostic prefix in two
cases. Both logs already showed the expected failure and neither model
directory contained an output. The saved initial comparison SHA-256 is
`2d04277ffdf9a627cf3d2a36f0189c9a174132151123cf2d132afe7d2319940f`
([initial comparison](../artifacts/gate_e/accelerated_review_initial_comparison_20261202.json)).
The parser correction only handles that prefix under the exact
reviewed failure code/detail; the old and new terminal outputs were
read again without rerunning workers or overwriting the receipt.
The corrected comparison has no missing required comparison.

[Synthetic preflight](../artifacts/gate_e/accelerated_review_synthetic_preflight_20261202.json):
the first test-only container could not read the Dockerfile referenced
by one test. Public data was not launched. The exact committed definition
was mounted read-only in the same immutable image for the test-only
recheck: 359 tests passed, one non-Linux-only test was skipped, and none of
the required suites was skipped. The final JUnit SHA-256 is
`e9b11d0549a1a3dd200fcbdd48bf80ac596da1d71b48b512f31ba067d854add1`.
The full guarded D-016 run was then an exact match to its archived
baseline across the original 28 stage outputs; the new audit is an
additional output. Both preflight and public run used image
`sha256:9a922845ad80ecd29244a84766639b1f7ca0810bf9465c04d2d63c99e5aa6e1a`.
The [preflight receipt](../artifacts/gate_e/accelerated_review_preflight_receipt_20261202.json)
retains the two JUnit summaries, exact skipped and failed test IDs, hash of
the read-only mounted Dockerfile, and the ordering of both checks relative
to the first public attempt. The Dockerfile is test-only evidence mounted
from the exact checked-out commit; it does not enter a public worker.

## Scope and decision

For the fixed three public inputs, equivalence was confirmed only through
the stages both versions executed: input, feature processing, COLMAP import
and geometric verification, and the mapper's failure. Both accelerated
operations (eFAST and Eq. (3)) are in the compared front end. Neither public
run reached the downstream frequency, geometry, or optimization stages;
their equivalence evidence is synthetic D-016 only. These three failures
do not establish performance for the remaining 69 scenes or refute the paper.

The comparison has no observed difference that warrants another identical
attempt. The one authorized rerun is complete; full 72 execution was not
authorized and is not automatically triggered by this report. It requires a
separate user decision and independent review. If publication-
level TOPSPIN comparison is needed, seek the authors' unpublished input,
track, and COLMAP settings. A changed interpretation or threshold would
require a separate preregistered experiment and must not replace these results.

## Orchestration and comparison source identities

The files below are byte-for-byte copies of the executed source on the 4070PC,
archived for audit only; they are not eSfO worker code or authorization to run
again. The only comparator source difference is removing an exact typed
diagnostic prefix when both the reviewed failure code and detail agree.

| Source | SHA-256 |
|---|---|
| [Initial comparator](../artifacts/gate_e/replay_v2_source/compare_review_v2.py) | `74a2e940f9ede1ad35d4ec796ece0b5025dabce5b602a684968f3bd38bb1a8a7` |
| [Read-only reparse comparator](../artifacts/gate_e/replay_v2_source/compare_review_v2_reviewed_parser.py) | `fd8f21f308e2888efe95037b51d1ebd9ee88baf4a56723a3c9ff165fe74fe2b0` |
| [Monitor](../artifacts/gate_e/replay_v2_source/run_review_v2_monitored.sh) | `bcb7b02c642d96505ccf2e82109920e4f022ff83d85774ce3768cf4a9e377a6c` |
| [Preflight driver](../artifacts/gate_e/replay_v2_source/preflight_then_run_v2_r2.sh) | `84ea926f5bb46967d04beff07b4d150876f99b70d3b7f26fe49135bf7f286604` |

Claude Code's final review of `7fcd9c1` accepted the preserved source and
both comparison records, the same-image preflight chronology, and the
limited scope of equivalence. No blocking finding remains; this acceptance
applies to the completed diagnostic record and does not authorize new runs.
