# Original fixed TOPSPIN review: terminal result

All three preregistered diagnostic scenes finished on the 4070PC by
2026-12-01 18:10 JST. No scene was restarted or omitted. The frozen launch
revision was `1a5c0a27a08dbe969a119ce772c6011c3ec0851e`. The
[path-free report](../artifacts/gate_e/original_review_terminal_20261201.json)
was generated from the original saved files without rerunning any stage.
The ledger and summary SHA-256 are embedded in that report; the terminal
summary hash is `75a695289058f54689395bc545bdbe89ca89f722b9f162d09047550fb20559c7`.

| Scene | Elapsed | Shared-track image pairs | Pairs with verified inliers | Verified inlier rows (max per pair) | Result |
|---|---:|---:|---:|---:|---|
| Camera diagonal slow | 75 m 16 s | 36,835 | 0 | 0 (0) | No usable pair in the mapper |
| Hubble perpendicular medium | 56 m 36 s | 1,989,150 | 0 | 0 (0) | No usable pair in the mapper |
| TDRS side-on fast | 4 h 46 m 9 s | 172,584 | 12 | 185 (17) | No initial pair |

For each scene the original process exit from COLMAP mapper was 1, and
the recorded label remains `colmap_execution_failure`. This is not
evidence of an environment crash. The first two had no geometrically
verified inliers. TDRS had verified pairs, but each contained only
15–17 verified correspondence rows. The pinned COLMAP's
[initial pair default](https://github.com/colmap/colmap/blob/3.9.1/src/colmap/sfm/incremental_mapper.h)
was 100 and its
[two relaxations](https://github.com/colmap/colmap/blob/3.9.1/src/colmap/controllers/incremental_mapper.cc)
only reduced it to 25, so none could qualify by inlier count. Its logs
confirm repeated failure to find the initial pair and the directory
contained no sparse model. This is an evidence-based diagnosis under
D-012, not a rewrite of the original labels. Cleanup was confirmed for
all three owned containers. Neither OOM nor timeout was recorded.

Result: zero of three reconstructed under this frozen interpretation.
Track duration is available for three scenes as a descriptive diagnostic
only; optimized frequency and Fig. 10-style paired residuals are
unavailable for every scene. Frequency errors and metric CAD/axis
errors cannot be inferred. This sample is not the paper's performance,
does not refute it, and provides no basis for changing parameters or
selecting outcomes.

Any new accelerated run must use separate outputs, keep all three scene
identities and parameters fixed, and be declared explicitly as a
paired cross-revision equivalence/runtime check, not as a replacement
for the original result or an attempt to obtain a better score. Full 72
execution is not authorized by this report.
