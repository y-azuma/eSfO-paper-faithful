"""Synthetic matched-observation oracle; no TOPSPIN inputs are accessed."""

from dataclasses import replace

import gtsam
import numpy as np
import pytest

from esfo.colmap import (
    Calibration,
    ExtractedColmapModel,
    IndexedView,
    ModelSummary,
    validate_track_point_mapping,
)
from esfo.geometry import RegisteredTrajectory
from esfo.gtsam_backend import (
    OrbitFactorBinding,
    OrbitFactorKeys,
    OrbitFactorMeasurement,
    OrbitOptimizationDiagnostics,
    OrbitOptimizationResult,
    build_factor_observations,
)
from esfo.topspin_reprojection import build_topspin_reprojection_comparison


def _fixture(*, bad_colmap_depth=False, bad_orbit_depth=False):
    def view(image, track_ids, xy):
        return IndexedView(
            image, image, 30.0 * image, f"window_{image:06d}.png",
            np.asarray(track_ids), np.asarray(xy),
        )

    calibration = Calibration(10.0, 20.0, 30.0, 40.0, 0.1, 0.0, 0.0, 0.0, 0.0)
    views = (
        view(1, (7, 12), ((30.12500005, 47.5), (80.0, 90.0))),
        view(2, (7,), ((100.0, 110.0),)),
        view(3, (3, 7, 12), ((50.0, 51.0), (31.8, 39.9), (60.0, 70.0))),
        view(4, (7,), ((120.0, 130.0),)),
    )
    point_tracks = {
        21: ((1, 0), (3, 1)),
        22: ((1, 1),),
        23: ((3, 2),),
    }
    mapping = validate_track_point_mapping(views, point_tracks)
    assert mapping.unique_pairs == ((7, 21),)
    assert mapping.split_track_ids == (12,)
    Rz = np.asarray([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    trajectory = RegisteredTrajectory(
        np.asarray([1, 3, 4]), np.asarray([0.03, 0.09, 0.12]),
        np.stack([Rz, np.eye(3), np.eye(3)]),
        np.asarray([[1., 2., 0.], [0., -1., -10. if bad_colmap_depth else 0.], [0., 0., 0.]]),
    )
    model = ExtractedColmapModel(
        ModelSummary(0, 3, 3), trajectory, mapping, np.asarray([7]),
        np.asarray([21]), np.asarray([[2.0, 1.0, 10.0]]), point_tracks, (2,), {},
    )
    factors = build_factor_observations(views, model)
    keys = OrbitFactorKeys.conventional(0)
    bindings = tuple(
        OrbitFactorBinding(
            keys,
            OrbitFactorMeasurement(item.time_s, 0.03, calibration.camera_matrix, item.observed_xy),
        )
        for item in factors.observations
    )
    values = gtsam.Values()
    values.insert(keys.point_w, np.asarray([2.0, 1.0, -10.0 if bad_orbit_depth else 10.0]))
    values.insert(keys.center_w, np.zeros(3))
    values.insert(keys.radius, 1.0)
    values.insert(keys.frequency_hz, 0.0)
    values.insert(keys.R0, gtsam.Rot3())
    values.insert(keys.normal_raw, np.asarray([0.0, 0.0, 1.0]))
    values.insert(keys.u_raw, np.asarray([1.0, 0.0, 0.0]))
    optimization = OrbitOptimizationResult(
        values, OrbitOptimizationDiagnostics(4, 0, 4 if bad_orbit_depth else 0),
    )
    return dict(
        model=model, views=views, calibration=calibration, factors=factors,
        bindings=bindings, optimization=optimization,
    )


def test_paired_reprojection_uses_identical_keyed_observations_and_pixels(tmp_path) -> None:
    result = build_topspin_reprojection_comparison(**_fixture())
    metadata = result.metadata()
    assert metadata["status"] == "available"
    assert metadata["selected_colmap_observation_count"] == 4
    assert metadata["d009_factor_count"] == 4
    assert metadata["matched_observation_count"] == 2
    assert metadata["residual_count_per_method"] == 2
    assert metadata["colmap"]["count"] == metadata["orbit_after"]["count"] == 2
    assert metadata["colmap"]["rmse_px"] == pytest.approx(np.sqrt(
        (0.12500005**2 + 0.5**2 + 0.2**2 + 0.1**2) / 2.0,
    ))
    arrays = result.arrays()
    np.testing.assert_array_equal(arrays["keys"], [[7, 21, 1, 1, 0], [7, 21, 3, 3, 1]])
    # A projection-space comparison uses the same original Float64 Eq. (4)
    # measurement in both methods, including its sub-Float32 position.
    xy = np.asarray([[30.12500005, 47.5], [31.8, 39.9]])
    np.testing.assert_array_equal(arrays["observed_xy"], xy)
    np.testing.assert_allclose(arrays["colmap_residual_xy"], [[30, 48], [32, 40]] - xy)
    np.testing.assert_allclose(arrays["orbit_residual_xy"], [[31, 42], [31, 42]] - xy)
    assert all(not array.flags.writeable for array in arrays.values())
    artifact = tmp_path / "paired_reprojection.npz"
    np.savez_compressed(artifact, **arrays)
    with np.load(artifact, allow_pickle=False) as reconstructed:
        for name, array in arrays.items():
            np.testing.assert_array_equal(reconstructed[name], array)


@pytest.mark.parametrize(("fixture_kwargs", "reason", "invalid_colmap", "invalid_orbit"), [
    ({"bad_orbit_depth": True}, "final_nonpositive_depth", 0, 4),
    ({"bad_colmap_depth": True}, "invalid_colmap_projection_on_matched_scope", 1, 0),
])
def test_invalid_depth_never_silently_shrinks_matched_population(
    fixture_kwargs, reason, invalid_colmap, invalid_orbit,
) -> None:
    result = build_topspin_reprojection_comparison(**_fixture(**fixture_kwargs))
    metadata = result.metadata()
    assert metadata["status"] == "unavailable"
    assert metadata["reason"] == reason
    assert metadata["matched_observation_count"] == 2
    assert metadata["invalid_colmap_projection_count"] == invalid_colmap
    assert metadata["final_nonpositive_depth_count"] == invalid_orbit
    assert metadata["residual_count_per_method"] == 0
    assert metadata["colmap"] is metadata["orbit_after"] is None
    assert result.colmap_residual_xy.shape == result.orbit_residual_xy.shape == (0, 2)


def test_misaligned_bindings_are_rejected_instead_of_comparing_other_pixels() -> None:
    inputs = _fixture()
    bindings = list(inputs["bindings"])
    binding = bindings[0]
    bindings[0] = replace(
        binding,
        measurement=replace(binding.measurement, observed_xy=np.asarray([29.0, 47.5])),
    )
    with pytest.raises(ValueError, match="binding does not match selected-model feature"):
        build_topspin_reprojection_comparison(**{**inputs, "bindings": bindings})
