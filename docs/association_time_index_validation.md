# Exact time index for Eq. (3) cluster association

This branch extends the synthetic-reviewed native eFAST implementation. It
changes candidate enumeration only, with no authorization to execute TOPSPIN.
The existing public run, outputs and method revision are unchanged.

## What changes and why it is exact

Compute each original cluster's head and tail once as before. Sort heads
by `(time, cluster ID)` once, then use two binary searches to retain heads
in a conservative forward time range. For every retained candidate use
the original scalar `np.linalg.norm(head - tail)`, strict `< phi` test,
and lexicographic `(distance, head time, cluster ID)` choice. The original
weak-component merge, diagnostics, track ordering, and Eq. (4) are unchanged.

For normal float64 radii at least `sqrt(tiny)`, if a head is later than
`nextafter(tail_time + 2*phi, +inf)`, the rounded forward time difference
is at least `2*phi`. Its square is normal, so the float64 Euclidean norm
cannot be less than `phi`. The deliberately loose upper bound rounds
outward; nearby/tied candidates are still passed to the reference norm.
The lower bound skips only heads strictly before the tail, as before.
If the radius or any descriptor falls outside the guarded float64 range,
the implementation uses the original exhaustive scan. The bounded case
limits descriptor magnitudes to `sqrt(max)/4` so three squared component
differences cannot overflow. Capacity of the time window is data-dependent;
if all heads are close in time, the worst case remains quadratic.

## Preregistered synthetic acceptance criteria

Retain an explicit exhaustive mode as a reference. Compare on randomized
and adversarial synthetic clusters (ties, strict gate, day-scale offsets,
underflow, repeated times and permutations), and on the entire D-016 raw
synthetic fixture with the same native eFAST, density and HDBSCAN output
for both association paths. Differences in distance/observation bits, edge
choices, components, diagnostics, track arrays, corrected views and raw
COLMAP input are failures. Compare both guarded workers' saved COLMAP model,
orbit/point and reprojection arrays and final metrics with no tolerance.
Timing has no acceptance threshold and is not a TOPSPIN runtime estimate.

Report the exact source/extension identities and submit for independent
review before adoption. No changes to feature selection, matching radius,
dataset, solver, or public experiment settings are within this comparison.

## Measured synthetic evidence

The [Mac differential](../artifacts/association_time_index/d016_association_mac.json)
used the clean `a5e961a` revision. Both searches received the same 15,348
clusters produced from 414,721 raw synthetic events with the same native
eFAST, density and HDBSCAN. The timed scope includes descriptor calculation,
the search, component merge, track construction and diagnostics:
188.858 s exhaustive versus 5.863 s indexed (32.2× for this fixture).
All edge distances, components, track/diagnostic data, Eq. (4) observation
values, corrected views and COLMAP input were identical, including 14,133
observations and 867,472 raw correspondence rows in 7,875 image pairs.
There was no public-data input. The complete Mac suite had 325 passes and
3 skips; the 28 focused association/track tests also passed on Linux.

The [4070PC differential](../artifacts/association_time_index/d016_sidecar_4070.json)
verified all eight checkpoint stages and 28 output identities per worker
in the indexed run and the already verified archived Python baseline.
The same comparator as for [native eFAST](efast_native_validation.md)
found exact equality of raw COLMAP input, five logical SQLite tables,
six selected COLMAP model files, 23 numerical arrays, final metrics and
diagnostics. No tolerance or selection change was needed. Both accelerated
Linux images contained the same eFAST extension byte for byte:
`62cf9a5349df0c725a18a3a8afb0d284a5d280e0004b8b27d754ae2780f473a8`.

On the same synthetic fixture, total guarded wall times were 664.62 s
for original Python, 609.00 s with native eFAST only, and 394.25 s with
native eFAST plus the time index. The corresponding frontend checkpoint
intervals were approximately 285 s, 247 s, and 17 s. These were separate
executions, not repeated timed trials or estimates for TOPSPIN. The final
signed frequency stayed at 0.26041910627242965 Hz, with 12,524 factors and
no nonpositive final depth. The new synthetic container was removed;
peak cgroup memory was 591,097,856 bytes. The original public job was not
modified or rerun.

## Independent review

On 2026-12-01, Claude Code reviewed `a5e961a` and the evidence commit
`6c67e18`, checked both evidence hashes, and approved the Eq. (3) time
index as equivalent to exhaustive candidate search with no blockers.
Independent checks covered 3,000 adversarial synthetic cases and four
explicit exhaustive-fallback cases. The approval applies to method
equivalence and does not change the scope or source identity of the
previously authorized TOPSPIN evaluation. Recheck the locked equality
criteria if the code or native extension changes again.
