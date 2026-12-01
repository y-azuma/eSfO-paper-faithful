# Read-only coordinate evidence for Eq. (4)

The observation in Eq. (4) is a mean of sensor-plane event coordinates in
each existing track/window. The reconstruction path undistorts that mean
once with the calibrated `K` and distortion parameters and passes the
corrected `views.npz` to COLMAP and to the orbit graph. This change does not
modify the mean, window membership, undistortion, track order, or downstream
inputs. It does not attempt to confirm which distortion convention was used
in unpublished author code.

Future workers also write `work/02_frontend/raw_eq4_observations.npz`. It is a
checkpoint-hashed record of the original track IDs, window indices, contributor
counts, times, float64 mean `(x,y)` pairs, and the producer's OpenCV native
extension hash, version, system and machine. No individual event rows or
synthetic observations for empty windows are added. The file is not read by
reconstruction. The read-only reporter checks alignment with `views.npz`
and the already-recorded calibration, and only emits scalar diagnostics and
file hashes, never the coordinates. The bitwise comparison runs only when
the local OpenCV identity matches the producer's. A different or unavailable
runtime is marked unavailable; a numerical discrepancy with matching
identity is a per-scene `mismatch`, with the differing-row count and maximum
pixel discrepancy, and does not erase other scene results. Tampered archives
or mismatched observation keys still stop the integrity check. An old run
without the file remains unavailable; there is no inverse-undistortion,
backfill, replay, or reassignment of an old result.

## Result-independent validation

The Mac worker test
`tests/test_topspin_worker.py::test_success_preserves_exact_artifacts_and_distortion`
runs the eight pipeline stages with deterministic synthetic observations,
nonzero radial distortion, and fixture COLMAP command transport. The original
`c24a50b` archive and candidate checkout were tested separately with the same
interpreter and distinct `pytest --basetemp` roots. All 28 existing files under
their `work/work` result directories matched byte for byte, including the
corrected views, raw correspondences, SQLite database, frequency, orbit/points,
and paired reprojection residuals. The only added output was the raw Eq. (4)
archive; this comparison was repeated after adding the OpenCV identity.
Checkpoint envelopes encode the extra artifact and run provenance and
are not expected to match. See the [comparison record](../artifacts/gate_e/eq4_archive_synthetic_differential.json).

This is synthetic worker-plumbing and dataflow evidence, not an end-to-end
test of the detector or pinned COLMAP binary. No public data was processed by
the changed worker. The prior three-scene batch retains its original
worker, exact identity, stage records and scope. An independent code review
is distinct from authorization to run any public scene at a new revision.

## Independent review

Claude Code reviewed `5b557b1` and the follow-up `73d6859` on 2026-12-01.
The final review found no blocking issue and independently ran 357 tests on
Linux (three skipped). The Mac run with both optional synthetic checks
enabled passed 359 (one Linux-only skip). The build identity includes the
native binary, OpenCV version, OS and architecture; it does not distinguish
CPU models within the same architecture. If an audit reports `mismatch`,
repeat the read-only audit on the producing host before attributing the
difference to the pipeline. Do not rerun the scene to resolve it.
