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
