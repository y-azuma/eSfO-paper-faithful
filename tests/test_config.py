from __future__ import annotations

from dataclasses import replace

import hdbscan
import numpy as np
import pytest

from esfo import frontend
from esfo.config import (
    FrontendConfig,
    assert_reference_config,
    config_from_dict,
    reference_mismatches,
)
from esfo.data import EventSequence
from esfo.experimental import (
    run_frontend_raw_sensitivity,
    run_frontend_sensitivity,
)
from esfo.frontend import cluster_corners, density_filter, run_frontend_raw


def test_default_frontend_config_is_the_only_reference_configuration() -> None:
    reference = FrontendConfig()
    assert reference_mismatches(reference) == []
    assert_reference_config(reference)

    sensitivity = replace(reference, timestamp_scale_us_to_ms=1e-6)
    mismatches = reference_mismatches(sensitivity)
    assert any("timestamp_scale_us_to_ms" in item for item in mismatches)
    with pytest.raises(ValueError, match="reference|timestamp_scale_us_to_ms"):
        assert_reference_config(sensitivity)


def test_config_loader_accepts_only_bare_or_frontend_namespace() -> None:
    bare = config_from_dict({"density_radius": 8.0})
    nested = config_from_dict({"frontend": {"density_radius": 8.0}})
    assert bare == nested
    assert bare.density_radius == 8.0

    with pytest.raises(ValueError, match="frontend|unknown|experimental"):
        config_from_dict(
            {
                "frontend": {},
                "experimental": {"harmonic_correction": True},
            }
        )


def test_unknown_or_misspelled_options_fail_closed() -> None:
    with pytest.raises(ValueError, match="unknown|unexpected|field"):
        config_from_dict({"density_raduis": 7.0})


def test_frozen_hdbscan_and_window_defaults_match_gate_zero() -> None:
    config = FrontendConfig()
    assert config.timestamp_scale_us_to_ms == 1e-3
    assert (config.efast_inner_min_arc, config.efast_inner_max_arc) == (3, 6)
    assert (config.efast_outer_min_arc, config.efast_outer_max_arc) == (4, 8)
    assert config.density_radius == 7.0
    assert config.density_neighbors == "raw_events"
    assert config.density_distance_domain == "t_ms_x_y"
    assert config.density_threshold_scope == "per_polarity_whole_sequence"
    assert config.hdbscan_min_cluster_size == 10
    assert config.hdbscan_min_samples is None
    assert config.hdbscan_cluster_selection_epsilon == 5.0
    assert config.hdbscan_metric == "euclidean"
    assert config.hdbscan_cluster_selection_method == "eom"
    assert config.hdbscan_approx_min_span_tree is True
    assert config.hdbscan_allow_single_cluster is False
    assert config.association_descriptor_events == 5
    assert config.association_radius == 30.0
    assert config.track_window_ms == 30.0


def test_reference_runner_rejects_sensitivity_configuration() -> None:
    events = EventSequence.from_arrays(
        t_us=[], x=[], y=[], p=[], width=8, height=8,
    )
    sensitivity = replace(FrontendConfig(), timestamp_scale_us_to_ms=1e-6)
    with pytest.raises(ValueError, match="experimental|reference"):
        run_frontend_raw(events, sensitivity)


def test_reference_component_apis_reject_sensitivity_configuration() -> None:
    events = EventSequence.from_arrays(
        t_us=[], x=[], y=[], p=[], width=8, height=8,
    ).to_relative_ms()
    density_sensitivity = replace(
        FrontendConfig(), density_neighbors="corner_events",
    )
    clustering_sensitivity = replace(
        FrontendConfig(), hdbscan_cluster_selection_epsilon=4.0,
    )
    with pytest.raises(ValueError, match="experimental|reference"):
        density_filter(events, [], density_sensitivity)
    with pytest.raises(ValueError, match="experimental|reference"):
        cluster_corners(events, [], clustering_sensitivity)


def test_experimental_runner_is_labelled_and_rejects_reference_profile() -> None:
    events = EventSequence.from_arrays(
        t_us=[], x=[], y=[], p=[], width=8, height=8,
    )
    sensitivity = replace(FrontendConfig(), timestamp_scale_us_to_ms=1e-6)
    output = run_frontend_raw_sensitivity(events, sensitivity)
    assert output.evidence_class == "Experimental"
    assert any("timestamp_scale_us_to_ms" in item
               for item in output.reference_mismatches)
    with pytest.raises(ValueError, match="non-reference"):
        run_frontend_raw_sensitivity(events, FrontendConfig())


def test_relative_experimental_runner_cannot_mislabel_timestamp_scale() -> None:
    raw = EventSequence.from_arrays(
        t_us=[], x=[], y=[], p=[], width=8, height=8,
    )
    scale_sensitivity = replace(
        FrontendConfig(), timestamp_scale_us_to_ms=1e-6,
    )
    with pytest.raises(ValueError, match="raw EventSequence"):
        run_frontend_sensitivity(raw.to_relative_ms(), scale_sensitivity)

    density_sensitivity = replace(
        FrontendConfig(), density_neighbors="corner_events",
    )
    output = run_frontend_sensitivity(
        raw.to_relative_ms(), density_sensitivity,
    )
    assert output.evidence_class == "Experimental"


@pytest.mark.parametrize(("scale", "axis"), [(1e-6, "t_s"), (1.0, "t_us"), (0.0025, "t_metric")])
def test_metric_time_sensitivity_keeps_physical_eq4_membership(monkeypatch, scale, axis) -> None:
    offsets_us = np.array([0, 30_000, 60_000, 60_001, 90_000, 120_000, 125_000])
    raw = EventSequence.from_arrays(
        t_us=1_000_000 + offsets_us, x=[1, 2, 3, 4, 6, 8, 9],
        y=[10, 20, 30, 40, 60, 80, 90], p=[0] * 7, width=16, height=96,
    )
    detection_times, clustering_times = [], []

    def mark_all_corners(self, events):
        detection_times.append(events.t_ms.copy())
        return np.ones(len(events), dtype=np.bool_)

    def fixed_membership(self, points):
        clustering_times.append(points[:, 0].copy())
        return np.zeros(len(points), dtype=np.int64)

    monkeypatch.setattr(frontend._EFastDetectorUnchecked, "detect_events", mark_all_corners)
    monkeypatch.setattr(hdbscan.HDBSCAN, "fit_predict", fixed_membership)
    reference = run_frontend_raw(raw)
    selected = replace(FrontendConfig(), timestamp_scale_us_to_ms=scale)
    experimental = run_frontend_raw_sensitivity(raw, selected)
    result = experimental.result

    # The independent fixture fixes HDBSCAN membership; density cannot change
    # it because every pair is separated by >7 pixels on the y-axis alone.
    assert result.observations == reference.observations
    assert [(o.window_index, o.time_ms, o.x, o.y, o.event_count) for o in result.observations] == [
        (1, 30.0, 3.0, 30.0, 1), (2, 60.0, 5.0, 50.0, 2), (3, 90.0, 8.0, 80.0, 1),
    ]
    np.testing.assert_array_equal(detection_times[0], offsets_us / 1000.0)
    np.testing.assert_array_equal(detection_times[1], detection_times[0])
    np.testing.assert_array_equal(clustering_times[0], offsets_us / 1000.0)
    np.testing.assert_array_equal(clustering_times[1], offsets_us * scale)
    np.testing.assert_array_equal(result.association.tracks[0].points_txy[:, 0], clustering_times[1])
    assert reference.clustering.metadata["coordinate_order"] == ("t_ms", "x", "y")
    assert result.clustering.metadata["coordinate_order"] == (axis, "x", "y")
    assert result.clustering.metadata["metric_time_units_per_us"] == scale
    assert result.clustering.metadata["eq4_observation_time_unit"] == "ms"


def test_boolean_options_do_not_accept_strings() -> None:
    with pytest.raises(ValueError, match="boolean"):
        config_from_dict({"density_include_query": "false"})
