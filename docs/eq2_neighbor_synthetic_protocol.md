# Eq. (2) neighbor membership: synthetic identity diagnostic (2026-12-03)

Written before executing either arm. A diagnostic, not a camera simulation,
an independent TOPSPIN test, a tuning set, or a new paper-reference profile.
The two arms process the same ordered raw sequence with the real eFAST,
HDBSCAN, association and Eq. (4) implementation. `raw_events` is frozen;
`corner_events` is experimental. `density_neighbors` is the sole change;
in particular the distance remains `(t_ms,x,y)`, lambda=7, and the
whole-record per-polarity threshold rule and physical windows are identical.

**Fixed input.** 128x96, 600 ticks at 2 ms spacing, twelve persistent
landmark IDs on projected, repeating elliptical paths (1.2 s period).
The first two paths pass close/cross in projection, four IDs disappear for
the middle fifth then return. Alternate polarities with time and ID. Model
each local corner by emitting short contiguous inner/outer ring arcs then a
center event. Add spatially localized straight edge clutter plus sparse
uniform noise (seed 20261203). This artificial emitter exercises mechanical
identifiability; it does not model brightness, parallax or sensor response.
Only the deliberately emitted **center** event has scoring truth; an arc or
clutter event, even from an identifiable source, is not scored as a corner
with a landmark ID. Stably sort by timestamp and retain the source row; truth
is never passed to eFAST, density, clustering, association or observations.

**Predefined measurements, both arms, no retuning.** Count raw, eFAST,
kept, HDBSCAN, tracks, assigned center events, observed landmark IDs, and
Eq. (4) support per window (including zeroes). Count retained/assigned
centers also relative to *all* emitted centers and eFAST-detected centers.
For tracks with at least one true center, report fraction containing more
than one physical ID (mixing); for represented physical IDs report fraction
in more than one track (fragmentation), and report missing IDs separately.
Also show full assignment contingency counts and minority-center fraction
per track aggregated over assigned centers. If a denominator is zero its
fraction is undefined, not zero. Check equal raw/detected data across arms.
First run counts even if results are poor, with no fixture or parameter
search. Directional results apply only to this synthetic fixture. Neither a
track count nor a true center on a track certifies 3D geometry.
