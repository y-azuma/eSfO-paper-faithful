# Eq. (2) synthetic repeat, version 2: commit before either arm

The v1 experiment was written down before measurement, but its source and
protocol were **not committed before execution**. Its results have already
been seen. Do not redatestamp v1 or treat that run as a blind confirmation.
This additional, prospective run uses seed 20261204 for the sparse uniform
noise only. All twelve paths, all injected centers, visibility/edge patterns,
sensor model, ring support, times, polarity schedules, both front-end
profiles, and existing metrics remain exactly as in v1. This repeat tests
robustness to that nuisance realization, **not** to new geometries.

Before running either arm, commit this document, the wrapper and all v1
synthetic methods/metrics. Run once from that SHA with the command below.
The wrapper checks the committed contents against the files used; it refuses
to overwrite outputs. Use the same Python environment as v1. No seed search,
threshold adjustment, alternate data, or profile promotion after measurement.
The only difference between arms is the Eq. (2) neighbor set. No geometry or
speed is estimated from this artificial fixture. The v1 output and generator
remain unmodified.

**New metric (fixed here):** for each of the 12 emitting physical IDs take
the largest number of its truth-labelled center events found in any single
predicted track, divided by the number of *all* its emitted center events,
not by the number surviving eFAST or Eq. (2). Classify IDs as missing
(zero assigned to any track), weak (>0 but <25% on the best single track),
or recovered (>=25%, inclusive, no purity gate). These classes are disjoint
and exhaustive. A mixed track can count in several IDs' best supports, so
use with the existing mix/contamination metrics; it is **not** perfect ID
recovery. Provide assignments, denominators and all best single-track counts
and fractions. Compare v1 observables (no acceptance threshold); report if
either of the pre-existing tradeoff directions fails to repeat. Threshold
25% only defines a descriptive support metric, not a reference hyperparameter.

From the repository root (replace COMMITTED_FULL_SHA):

    .venv/bin/python scripts/eq2_neighbors_synthetic_confirm.py --commit COMMITTED_FULL_SHA --out artifacts/gate_e/eq2_neighbor_synthetic_confirm_20261203.json
