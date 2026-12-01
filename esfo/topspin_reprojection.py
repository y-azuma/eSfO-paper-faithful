"""Observational, matched-scope residuals for a Fig. 10-style comparison.

This is not the orbit initialization/refinement report and is not a new
acceptance criterion. The paper does not specify an auditable observation
denominator for Fig. 10. Use the intersection of the selected COLMAP point
tracks and the existing D-009 graph so the two methods see identical pixels.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from .colmap import Calibration, ExtractedColmapModel, IndexedView
from .evaluation import summarize_residuals
from .gtsam_backend import (
    FactorObservationSet,
    OrbitFactorBinding,
    OrbitFactorKeys,
    OrbitOptimizationResult,
    _factor_evaluation,
)


KEY_COLUMNS = ("track_id", "point_id", "image_id", "window_index", "feature_index")
SCOPE = "selected_colmap_retained_features_on_bijective_d009_tracks"


def _readonly(value: Any, dtype: Any) -> np.ndarray:
    result = np.array(value, dtype=dtype, copy=True, order="C")
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class TopspinReprojectionComparison:
    """Residual arrays are jointly available or both empty, never filtered."""

    keys: np.ndarray
    observed_xy: np.ndarray
    colmap_residual_xy: np.ndarray
    orbit_residual_xy: np.ndarray
    selected_colmap_observation_count: int
    d009_factor_count: int
    final_nonpositive_depth_count: int
    invalid_colmap_projection_count: int
    unavailable_reason: str | None

    def arrays(self) -> dict[str, np.ndarray]:
        """Keyword arguments for an NPZ of aligned residuals and their keys."""

        return {
            "keys": self.keys,
            "observed_xy": self.observed_xy,
            "colmap_residual_xy": self.colmap_residual_xy,
            "orbit_residual_xy": self.orbit_residual_xy,
        }

    def metadata(self) -> dict[str, Any]:
        """Return JSON-compatible scope, availability, and denominators."""

        available = self.unavailable_reason is None
        colmap_summary = (
            vars(summarize_residuals(self.colmap_residual_xy)) if available else None
        )
        orbit_summary = (
            vars(summarize_residuals(self.orbit_residual_xy)) if available else None
        )
        return {
            "schema": "esfo-topspin-paired-reprojection-v1",
            "evidence_class": "exploratory_internal_consistency",
            "scope": SCOPE,
            "scope_note": (
                "A documented matched comparison, not an exact reproduction of "
                "the unstated Fig. 10 aggregation population"
            ),
            "observation_coordinate": "common_fixed_undistorted_eq4_float64",
            "colmap_storage_note": (
                "COLMAP internally stores input keypoints as float32; both "
                "diagnostics use the original full-precision Eq. (4) coordinates"
            ),
            "residual_sign": "predicted_minus_observed",
            "residual_unit": "pixels",
            "key_columns": list(KEY_COLUMNS),
            "status": "available" if available else "unavailable",
            "reason": self.unavailable_reason,
            "selected_colmap_observation_count": (
                self.selected_colmap_observation_count
            ),
            "d009_factor_count": self.d009_factor_count,
            "matched_observation_count": int(len(self.keys)),
            "residual_count_per_method": int(len(self.colmap_residual_xy)),
            "final_nonpositive_depth_count": self.final_nonpositive_depth_count,
            "invalid_colmap_projection_count": (
                self.invalid_colmap_projection_count
            ),
            "colmap": colmap_summary,
            "orbit_after": orbit_summary,
        }


def build_topspin_reprojection_comparison(
    *,
    model: ExtractedColmapModel,
    views: Sequence[IndexedView],
    calibration: Calibration,
    factors: FactorObservationSet,
    bindings: Sequence[OrbitFactorBinding],
    optimization: OrbitOptimizationResult,
) -> TopspinReprojectionComparison:
    """Compare the selected COLMAP projections with the final orbit values.

    The common keys are all registered, selected-model point-track features
    on bijectively initialized tracks. D-009-only factors remain untouched
    in the graph, but lack a direct COLMAP residual on this common scope.
    The denominator for each of the three relevant populations is explicit.
    """

    if not isinstance(model, ExtractedColmapModel) or not isinstance(
        calibration, Calibration,
    ):
        raise TypeError("model and calibration must be the validated COLMAP types")
    if not isinstance(factors, FactorObservationSet) or not isinstance(
        optimization, OrbitOptimizationResult,
    ):
        raise TypeError("factors and optimization must be the frozen D-009 types")
    if (len(factors.observations) != len(bindings)
            or optimization.diagnostics.factor_count != len(bindings)):
        raise ValueError("bindings must cover the complete D-009 factor set")
    view_by_image = {view.image_id: view for view in views}
    if len(view_by_image) != len(views):
        raise ValueError("view image IDs are not unique")
    pose_by_image = {
        int(image): index for index, image in enumerate(model.trajectory.view_ids)
    }
    mapped = {
        int(point_id): (int(track_id), point_index)
        for point_index, (track_id, point_id) in enumerate(model.mapping.unique_pairs)
    }
    expected: dict[tuple[int, int], int] = {}
    colmap_count = 0
    for point_id, track in model.point_observations.items():
        colmap_count += len(track)
        if point_id not in mapped:
            continue
        track_id, _ = mapped[point_id]
        for image_id, feature_index in track:
            view = view_by_image.get(image_id)
            if (
                image_id not in pose_by_image
                or view is None
                or feature_index >= len(view.track_ids)
                or int(view.track_ids[feature_index]) != track_id
            ):
                raise ValueError("selected-model point track does not match registered views")
            expected[image_id, track_id] = feature_index

    keys: list[tuple[int, int, int, int, int]] = []
    observed: list[np.ndarray] = []
    colmap_residuals: list[np.ndarray] = []
    orbit_residuals: list[np.ndarray] = []
    invalid_colmap_count = 0
    invalid_orbit_count = 0
    final_bad = optimization.diagnostics.final_nonpositive_depth_count
    intrinsic = calibration.camera_matrix
    t_ref_s = model.trajectory.time_s[0]
    for observation, binding in zip(factors.observations, bindings):
        feature_index = expected.pop((observation.image_id, observation.track_id), None)
        if feature_index is None:
            if observation.retained_in_colmap_point_track is True:
                raise ValueError("retained D-009 observation is absent from selected model")
            continue
        view = view_by_image[observation.image_id]
        point_index = observation.point_index
        expected_mapping = mapped.get(observation.point_id)
        xy = view.keypoints_xy[feature_index]
        pose_index = pose_by_image[view.image_id]
        if (
            expected_mapping != (observation.track_id, point_index)
            or not observation.registered_window
            or observation.retained_in_colmap_point_track is not True
            or observation.window_index != view.window_index
            or observation.time_s != view.time_ms / 1000.0
            or observation.time_s != model.trajectory.time_s[pose_index]
            or not np.array_equal(observation.observed_xy, xy)
            or not np.array_equal(
                observation.initial_point_w, model.mapped_points_w[point_index],
            )
            or not isinstance(binding, OrbitFactorBinding)
            or binding.keys != OrbitFactorKeys.conventional(point_index)
            or binding.measurement.time_s != observation.time_s
            or binding.measurement.t_ref_s != t_ref_s
            or not np.array_equal(binding.measurement.observed_xy, xy)
            or not np.array_equal(binding.measurement.intrinsic, intrinsic)
        ):
            raise ValueError("D-009 observation/binding does not match selected-model feature")
        keys.append((
            observation.track_id, observation.point_id, observation.image_id,
            observation.window_index, feature_index,
        ))
        observed.append(xy)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            camera_point = (
                model.trajectory.R_cw[pose_index] @ model.mapped_points_w[point_index]
                + model.trajectory.t_cw[pose_index]
            )
            if np.all(np.isfinite(camera_point)) and camera_point[2] > 0.0:
                nx, ny = camera_point[:2] / camera_point[2]
                residual = np.asarray([
                    calibration.fx * nx + calibration.cx,
                    calibration.fy * ny + calibration.cy,
                ]) - xy
                if np.all(np.isfinite(residual)):
                    colmap_residuals.append(residual)
                else:
                    invalid_colmap_count += 1
            else:
                invalid_colmap_count += 1
        if final_bad == 0:
            evaluated = _factor_evaluation(
                optimization.values, binding.keys, binding.measurement,
            )
            if evaluated.cheirality_penalty:
                invalid_orbit_count += 1
            else:
                orbit_residuals.append(evaluated.residual_xy)
    if expected or len(keys) != factors.diagnostics.retained_colmap_track_factor_count:
        raise ValueError("D-009 does not cover every common selected-model feature")
    if invalid_orbit_count:
        raise ValueError("orbit depth disagrees with optimizer diagnostics")
    if final_bad:
        reason = "final_nonpositive_depth"
    elif not keys:
        reason = "no_matched_observations"
    elif invalid_colmap_count:
        reason = "invalid_colmap_projection_on_matched_scope"
    else:
        reason = None
    return TopspinReprojectionComparison(
        keys=_readonly(np.asarray(keys).reshape(-1, len(KEY_COLUMNS)), np.int64),
        observed_xy=_readonly(np.asarray(observed).reshape(-1, 2), np.float64),
        colmap_residual_xy=_readonly(
            np.asarray(colmap_residuals if reason is None else []).reshape(-1, 2),
            np.float64,
        ),
        orbit_residual_xy=_readonly(
            np.asarray(orbit_residuals if reason is None else []).reshape(-1, 2),
            np.float64,
        ),
        selected_colmap_observation_count=colmap_count,
        d009_factor_count=len(bindings),
        final_nonpositive_depth_count=final_bad,
        invalid_colmap_projection_count=invalid_colmap_count,
        unavailable_reason=reason,
    )


__all__ = ["TopspinReprojectionComparison", "build_topspin_reprojection_comparison"]
