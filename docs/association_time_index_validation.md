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
