from __future__ import annotations

import math

import numpy as np
import pytest

from esfo.orbit_factor import evaluate_orbit_factor
from esfo.screw_line import project_screw_line


def _intrinsic(fx=5.0, fy=6.0, cx=3.0, cy=2.0):
    return np.asarray([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)


_AXIS_PARALLEL_TO_IMAGE = np.asarray([
    [0.0, 0.0, 1.0],
    [0.0, 1.0, 0.0],
    [-1.0, 0.0, 0.0],
])


def test_phase_independent_line_agrees_with_orbit_factor_at_visible_axis_points():
    theta, roll = 1.1, 0.33
    ca, sa = math.cos(theta), math.sin(theta)
    cb, sb = math.cos(roll), math.sin(roll)
    rotation = np.asarray([[cb, -sb, 0], [sb, cb, 0], [0, 0, 1]]) @ np.asarray([
        [ca, 0, sa], [0, 1, 0], [-sa, 0, ca],
    ])
    intrinsic = _intrinsic(95, 105, 100, 85)
    center = np.asarray([1.1, -2.5, 0.4])
    raw_normal = np.asarray([0.3, -0.4, 1.7])
    normal = raw_normal / np.linalg.norm(raw_normal)
    raw_u = np.asarray([0.7, 0.15, -0.31])
    radius = 1.4
    line = project_screw_line(intrinsic, rotation, radius, width=201, height=171)
    assert line.status == "available" and line.reason is None
    a, b, c = line.line_abc
    assert math.hypot(a, b) == pytest.approx(1)
    assert a > 0
    p0, p1 = (np.asarray(p) for p in line.endpoints_xy)
    tangent = p1 - p0
    for pixel in (p0, p1):
        assert 0 <= pixel[0] <= 200 and 0 <= pixel[1] <= 170
        assert abs(np.dot((a, b), pixel) + c) < 1e-12
    visible_count = 0
    for time_s in (-1.1, 0.52, 1.6, 9.0):
        for along in (-0.5, 0.0, 0.3, 1.0, 1.8):
            expected = evaluate_orbit_factor(
                point_w=center + along * normal, center_w=center, radius=radius,
                frequency_hz=0.37, R0=rotation, normal_raw=raw_normal, u_raw=raw_u,
                time_s=time_s, t_ref_s=0.48, intrinsic=intrinsic,
                observed_xy=np.zeros(2),
            )
            assert not expected.cheirality_penalty
            xy = expected.predicted_xy
            assert abs(np.dot((a, b), xy) + c) < 1e-11
            if 0 <= xy[0] <= 200 and 0 <= xy[1] <= 170:
                frac = ((xy - p0) @ tangent) / (tangent @ tangent)
                assert -1e-12 <= frac <= 1 + 1e-12
                visible_count += 1
    assert visible_count >= 8


def test_signed_radius_preserves_visible_half_line_and_is_scale_invariant():
    k = _intrinsic()
    # An axis directed along optical z has its vanishing point at (3,2).
    # The chosen spin radius selects the physically forward side of the line.
    left = project_screw_line(k, np.eye(3), 1.0, width=7, height=5)
    right = project_screw_line(k, np.eye(3), -1.0, width=7, height=5)
    assert left.line_abc == right.line_abc == (0, 1, -2)
    assert left.endpoints_xy == ((0, 2), (3, 2))
    assert right.endpoints_xy == ((3, 2), (6, 2))
    for scale in (1e-310, 1e200):
        assert project_screw_line(k, np.eye(3), scale, width=7, height=5) == left
        assert project_screw_line(k, np.eye(3), -scale, width=7, height=5) == right


def test_dense_axis_samples_match_only_forward_segment_in_the_viewport():
    def rz(theta):
        c, s = math.cos(theta), math.sin(theta)
        return np.asarray([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

    k = _intrinsic(fx=110, fy=100, cx=140, cy=100)
    width, height = 281, 201
    center = np.asarray([2.2, -1.1, 3.3])
    # A nontrivial right-handed world basis and a nonzero orbital phase.
    basis = np.asarray([[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]])
    phase = 1.27
    distances = np.geomspace(1e-3, 1e4, 4000)
    world_points = center + np.r_[-distances[::-1], 0, distances,][:, None] * basis[:, 2]
    for tilt, roll in ((-0.34, -0.5), (0.21, 1.4), (0.57, -1.1)):
        c, s = math.cos(tilt), math.sin(tilt)
        r0 = rz(roll) @ np.asarray([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
        r_cw = r0 @ rz(-phase) @ basis.T
        radial_world = basis @ np.asarray([math.cos(phase), math.sin(phase), 0.0])
        for radius in (-1.3, 1.3):
            camera_center = center + radius * radial_world
            camera_points = (world_points - camera_center) @ r_cw.T
            homogeneous_pixels = camera_points @ k.T
            with np.errstate(divide="ignore", invalid="ignore"):
                pixels = homogeneous_pixels[:, :2] / homogeneous_pixels[:, 2, None]
            in_frame = np.all((pixels >= 0) & (pixels <= [width - 1, height - 1]), axis=1)
            depth = camera_points[:, 2]
            forward = pixels[in_frame & (depth > 0)]
            backward = pixels[in_frame & (depth < 0)]
            assert len(forward) > 100 and len(backward) > 100
            line = project_screw_line(k, r0, radius, width=width, height=height)
            assert line.status == "available"
            first, last = np.asarray(line.endpoints_xy)
            segment = last - first
            f = ((forward - first) @ segment) / (segment @ segment)
            b = ((backward - first) @ segment) / (segment @ segment)
            assert np.all((-1e-12 <= f) & (f <= 1.0 + 1e-12))
            assert np.all((b < -1e-12) | (b > 1.0 + 1e-12))
            # The samples approach both the pixel-border and the vanishing
            # endpoint, so admitting only an interior subset also fails.
            assert np.min(f) < 0.02 and np.max(f) > 0.98


def test_axis_parallel_to_image_plane_has_full_clipped_segment_or_is_entirely_behind():
    k = _intrinsic()
    ahead = project_screw_line(k, _AXIS_PARALLEL_TO_IMAGE, 3.0, width=7, height=5)
    behind = project_screw_line(k, _AXIS_PARALLEL_TO_IMAGE, -3.0, width=7, height=5)
    assert ahead.endpoints_xy == ((0, 2), (6, 2))
    assert behind.line_abc == ahead.line_abc
    assert behind.status == "unavailable" and behind.reason == "behind_camera"
    assert behind.endpoints_xy is None


def test_center_can_be_behind_camera_while_the_axis_has_forward_visible_points():
    theta = -0.2
    c, s = math.cos(theta), math.sin(theta)
    rotation = np.asarray([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    assert -rotation[2, 0] < 0
    result = project_screw_line(_intrinsic(), rotation, 1.0, width=7, height=5)
    assert result.status == "available"
    assert result.endpoints_xy[0] == (0, 2)
    assert result.endpoints_xy[1] == pytest.approx((3 + 5 * math.tan(theta), 2))


def test_viewport_exclusion_or_degeneracy_has_explicit_status():
    rotation_at_infinity = np.asarray([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])
    examples = (
        (_intrinsic(), np.eye(3), 0.0, "degenerate_zero_radius"),
        (_intrinsic(), rotation_at_infinity, 1.0, "line_at_infinity"),
        (_intrinsic(cx=-1), np.eye(3), 1.0, "no_forward_projection_in_frame"),
        (_intrinsic(cy=-1), np.eye(3), 1.0, "out_of_frame"),
    )
    for k, pose, radius, reason in examples:
        result = project_screw_line(k, pose, radius, width=7, height=5)
        assert (result.status, result.reason, result.endpoints_xy) == ("unavailable", reason, None)


@pytest.mark.parametrize(
    ("k", "rotation", "radius", "width", "height"),
    [
        (np.zeros((3, 3)), np.eye(3), 1.0, 7, 5),
        (_intrinsic(), -np.eye(3), 1.0, 7, 5),
        (_intrinsic(), np.eye(3), math.nan, 7, 5),
        (_intrinsic(), np.eye(3), 1.0j, 7, 5),
        (_intrinsic(), np.eye(3), 1.0, 0, 5),
        (_intrinsic(), np.eye(3), 1.0, True, 5),
        (_intrinsic(), np.eye(3), 1.0, 7, 5.0),
    ],
)
def test_invalid_inputs_raise_value_error(k, rotation, radius, width, height):
    with pytest.raises(ValueError):
        project_screw_line(k, rotation, radius, width=width, height=height)
