"""Construct the frozen D-009 graph for a verified COLMAP initialization."""

from __future__ import annotations

from typing import Sequence

import gtsam

from .colmap import Calibration, ExtractedColmapModel, IndexedView
from .geometry import OrbitGeometryInitialization, R0Initialization
from .gtsam_backend import (
    FactorObservationSet, OrbitFactorBinding, OrbitFactorKeys,
    OrbitFactorMeasurement, build_factor_observations, make_orbit_custom_factor,
)


def build_reference_graph(
    views: Sequence[IndexedView],
    model: ExtractedColmapModel,
    geometry: OrbitGeometryInitialization,
    r0: R0Initialization,
    frequency_hz: float,
    calibration: Calibration,
) -> tuple[
    FactorObservationSet, gtsam.NonlinearFactorGraph, gtsam.Values,
    tuple[OrbitFactorBinding, ...],
]:
    """Share graph assembly with the synthetic proof, without added priors."""
    factors = build_factor_observations(views, model)
    graph = gtsam.NonlinearFactorGraph()
    values = gtsam.Values()
    keys = OrbitFactorKeys.conventional(0)
    values.insert(keys.center_w, geometry.center_w)
    values.insert(keys.radius, geometry.radius)
    values.insert(keys.frequency_hz, frequency_hz)
    values.insert(keys.R0, gtsam.Rot3(r0.rotation))
    values.insert(keys.normal_raw, geometry.normal_w)
    values.insert(keys.u_raw, geometry.u_w)
    for point_index, point in enumerate(model.mapped_points_w):
        values.insert(OrbitFactorKeys.conventional(point_index).point_w, point)
    bindings: list[OrbitFactorBinding] = []
    intrinsic = calibration.camera_matrix
    for observation in factors.observations:
        keys = OrbitFactorKeys.conventional(observation.point_index)
        measurement = OrbitFactorMeasurement(
            observation.time_s, geometry.t_ref_s, intrinsic, observation.observed_xy,
        )
        graph.add(make_orbit_custom_factor(keys, measurement))
        bindings.append(OrbitFactorBinding(keys, measurement))
    return factors, graph, values, tuple(bindings)
