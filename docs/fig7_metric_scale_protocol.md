# Fig. 7: one-variable sensitivity diagnostic (protocol, 2026-12-03)

This is a separate exploratory follow-up, not another attempt under the
original one-shot Fig. 7 gate, a new reference method, or a held-out test.
We know the previous failure. Its outputs and all other scenes are read-only.

**Fixed before running any arm.** One complete TOPSPIN v1 recording,
`hubble-diagonal-fast`, native calibration, no cropping or truth labels.
Archive SHA-256 `78ebe41ea48f9a164529e4cf9057e6b944f92285c4f7a1a165f1f3a178d0439e`,
events `23139fadd311016dc42ad8e2a9bb015002cc7e0f0af5faf62e432b207d59f5d4`,
calibration `cdbe1b14b8d7ec73bd105007995ecc12214dbee088a9caa154f6c14dca9a20ec`.
Run three conditions once, serially: ms (reference control), seconds, raw
microseconds. Multiply relative microseconds by 0.001, 0.000001 or 1
respectively **only** in the Euclidean metric for Eq. (2), HDBSCAN, and
Eq. (3). The alternatives were named in D-003; their selection is not a
result of this comparison. eFAST, sequence extent, Eq. (4) 30 ms windows,
20 ms FFT sampling, physical orbit timing, undistortion, COLMAP raw matching
and verification, mapper and later orbit optimization remain fixed.

Before public execution, review the design with Claude Code and test
the diagnostic adapters on synthetic data in the fixed runtime. Use the
4070 PC CPU-only, no network inside the container, immutable existing
worker image (4ace057d…), known diagnostic files mounted read-only, and a new
output root. All arms have the same limits: 26 GiB memory including swap
(no additional swap), 30 min wall clock total per arm and a disk watchdog
(12 GiB per arm or <20 GiB free, sampled, not a hard filesystem quota).
Keep terminal evidence and free all containers after completion or error.
Never re-run a public condition, tune a gate, pick a different scene, or
run variants concurrently. A failed **control identity check** stops the
experiment rather than validating a new pipeline by its output quality.
Independent resource failures in the two alternatives do not cancel the other.

For the control require bit-equivalent archived raw Eq. (4) observation
and undistorted view arrays, the archived raw Eq. (4) input-file SHA-256
`d7cc7139d09895636d3b195611497294ca2ad91a72536dac290e902a556623bb`,
and the original backend outcome: 137817 positive raw pairs, 226275 raw rows,
maximum 12, zero verified inliers and no orbit. Compare all three backends
regardless of window support; never infer verification or reconstruction
from a count gate. If an arm has no observations or terminates before the
database is written, distinguish measured zero from unavailable.

Primary explanatory measurements: count eFAST / Eq. (2) / non-noise /
clusters / associated tracks; before and after merge, report physical-window
occupancy including empty windows, max, median, and number reaching 15 and
25; then actual shared/verified pair supports, mapper/orbit outcome and
first failure. Identify backend resource censoring separately from algorithm
failure. A changed outcome tests sensitivity of this implementation to the
*joint* metric interpretation in three stages; it cannot identify an
individual stage's causal contribution, establish an author setting, or
reproduce their reported numerical accuracy. No best scale will be promoted.
