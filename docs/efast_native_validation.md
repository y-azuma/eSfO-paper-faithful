# Equivalent eFAST CPU acceleration

This separate branch accelerates the eFAST detector of the paper-reference
reproduction. It is not an authorization to run or rerun any TOPSPIN scene.
The previously authorized three-scene run continues on its original revision.
Any new public run requires a separate reviewed executable revision and the
appropriate scope authorization. Never replace, resume into, or discard an
attempt from the original run as part of this work.

## What changes

Only eFAST's event and arc loops move from Python/NumPy calls to compiled
CPU scalar loops. Both versions update the same polarity-separated surface
of active events before testing each event, in the original input order.
They use the same ring order, candidate lengths, border rule and strict
predicate: an arc passes only if every outside timestamp is older than the
oldest inside timestamp. Equal timestamps do not pass that comparison.
Unseen pixels are still `-inf`. The shared Python facade keeps input checks
and timestamp conversion. No relaxed floating-point comparisons are used.

The native extension is built by the frozen Cython toolchain. The Python
detector remains available for independent comparisons with
`EFastDetector(..., implementation="python")`. The guarded container
requires the compiled extension and records its binary hash. The source
identity includes the extension source and build recipe. The launcher also
checks that executable files still match the reviewed commit; older
authorizations cannot carry over to this new binary/source.

Density scores, whole-sequence HDBSCAN, associations, Eq. (4) time windows,
distortion, COLMAP, FFT and orbit optimization are unchanged. We do not
copy the external GPL detector into the package; its committed decision
fixture remains an independent oracle. This is equivalence to the frozen
reference implementation, not a claim of identity with the authors' build.

## Verification

1. Build/install with `python -m pip install --no-build-isolation -e .`
   in the pinned environment. Run `python -m pytest`. Check exact mask and
   SAE bits, including ties, borders, polarity, strided input, repeated calls
   and invalid input, and check the independent 13,000-decision oracle.
2. Run `python -m scripts.compare_efast_native` on the complete frozen
   D-016 synthetic fixture. Compare both detector variants, including exact
   mask, SAE, density, clusters, tracks, Eq. (4) observations, corrected views
   and raw COLMAP input. Timing is reported by stage, not extrapolated to
   TOPSPIN. `--efast-only` measures/exercises the detector only.
3. Run the native guarded worker with the same D-016 synthetic fixture and
   compare to the archived Python worker with
   `python -m scripts.compare_efast_native_sidecar --python-attempt <archive> --native-attempt <new>`.
   This validates the checkpoint chains, then checks exact COLMAP inputs,
   logical SQLite tables, model files, diagnostics and numerical arrays
   independently of container and timing metadata. Report any discrepancy
   rather than changing a tolerance after seeing a result.
4. Request independent review with code and evidence identities. Keep the
   public-data gate closed for this branch until the review and scope are
   explicitly recorded.

## Measured evidence

The [Mac differential](../artifacts/efast_native/d016_frontend_mac.json) ran
both implementations from the clean, detached `c53940e` source. For 414,721
events, eFAST took 43.532 s in Python and 0.06656 s in native code. The whole
front end took 292.087 s and 227.255 s respectively; the other stages also
varied, so this single pair is not an estimate of exact end-to-end savings.
The synthetic all-cluster association loop remains dominant. None of these
times is a TOPSPIN performance measurement.

The exact-match criteria in the procedure above were fixed before the runs:
both masks and SAE, density data, HDBSCAN labels, cluster/track ordering and
contents, Eq. (4) observations, corrected views and raw importer input must
match. The Mac differential passed with 312,204 corners, 120 tracks, 14,133
observations, and 867,472 correspondence rows in 7,875 pairs. The earlier
13,000-decision external oracle and the full Mac suite also passed (307
passed, 3 skipped).

The Mac extension was built with Cython 0.29.37 and Apple clang 21.0.0;
the separate 4070 worker image uses the same Cython version and Ubuntu GCC
11.4.0. In both cases the build recipe appends `-fno-fast-math` and
`-ffp-contract=off`. Timings exclude compilation. Binary identities belong
to particular builds and are not expected to be portable across compilers.
For new, unguarded evidence tools, use an explicit detector variant or
record the resolved implementation and binary hash. Do not replace an old
reference artifact with output from a checkout that chooses `auto`.

The [4070PC sidecar comparison](../artifacts/efast_native/d016_sidecar_4070.json)
matched the clean native `c53940e` worker with the archived `48ca751` Python
worker on the same D-016 raw input. Both completed all eight stages; the
comparator verified 28 output identities per run and the full checkpoint
chains. COLMAP inputs, all five compared logical SQLite tables, and all six
selected COLMAP model files were identical. The 23 arrays across views,
track ages, orbit/points and matched reprojections matched byte for byte.
The final signed frequency was 0.26041910627242965 Hz in both runs, with
12,524 factors, zero final nonpositive depths, and the same LM termination
and reprojection metrics. No numerical tolerance was applied.

The complete guarded synthetic execution took 664.62 s in the archived
Python run and 609.00 s in the native run (55.62 s shorter on this fixture).
These were separate runs, not a controlled repeated timing benchmark.
The native container was removed and its peak cgroup memory was
591,605,760 bytes. The original public-data execution was not changed.

## Independent review disposition

On 2026-12-01, Claude Code reviewed `c53940e` and the evidence commit
`537ad5f`, verified both evidence hashes, and approved method equivalence
with no blocking findings. The reviewer also ran an independent set of
small synthetic corner and SAE checks. This decision covers only the
tested implementation and evidence, not any public-data execution.

If a new build changes the extension hash, recheck at least the external
oracle and D-016 front-end equality before any public-data use. A future
public run must record its own reviewed revision and scope; the ongoing
Python run and its eventual results retain their original revision.
