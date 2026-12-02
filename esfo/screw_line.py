"""Read-only image geometry for the paper's Fig. 11 spin-axis projection."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np

from .orbit_factor import _validate_intrinsic, _validate_rotation


Pixel = tuple[float, float]
ImageLine = tuple[float, float, float]


@dataclass(frozen=True)
class ScrewLine:
    """Normalized pinhole line and visible segment in rectified pixel centers."""

    status: Literal["available", "unavailable"]
    reason: str | None
    line_abc: ImageLine | None
    endpoints_xy: tuple[Pixel, Pixel] | None


def _unavailable(reason: str, line: ImageLine | None = None) -> ScrewLine:
    return ScrewLine("unavailable", reason, line, None)


def _extent(name: str, value: int) -> float:
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
            or not 1 <= value <= 2**53):
        raise ValueError(f"{name} must be a positive integer image dimension")
    return float(int(value) - 1)


def _clip_line(line: ImageLine, xmax: float, ymax: float) -> tuple[Pixel, Pixel] | None:
    a, b, c = line
    # Express the more strongly constrained coordinate as intercept+slope*t,
    # with |slope| <= 1 and t the other pixel coordinate.
    x_dependent = abs(a) >= abs(b)
    if x_dependent:
        intercept, slope, dependent_max, independent_max = -c / a, -b / a, xmax, ymax
    else:
        intercept, slope, dependent_max, independent_max = -c / b, -a / b, ymax, xmax
    if not math.isfinite(intercept):
        return None
    lo, hi = 0.0, independent_max
    if slope == 0.0:
        if not 0.0 <= intercept <= dependent_max:
            return None
    else:
        z0, z1 = -intercept / slope, (dependent_max - intercept) / slope
        lo, hi = max(lo, min(z0, z1)), min(hi, max(z0, z1))
    if hi <= lo:
        return None

    def pixel(t: float) -> Pixel:
        dep = min(dependent_max, max(0.0, intercept + slope * t))
        return (dep, t) if x_dependent else (t, dep)

    return pixel(lo), pixel(hi)


def project_screw_line(
    intrinsic: np.ndarray,
    R0: np.ndarray,
    signed_radius: float,
    *,
    width: int,
    height: int,
) -> ScrewLine:
    """Project the final orbit's world axis through its center along its normal.

    In the frozen §5 reference convention, every world axis point
    `center_w + lambda * normal` has camera coordinates
    `R0 @ [-signed_radius, 0, lambda]`, independently of orbital phase.
    Normalize by the positive world scale `abs(signed_radius)` before
    projection; the sign is retained for the camera-facing half-line.
    This does not read events, change an estimate, or measure axis accuracy.

    Return an infinite normalized line plus finite endpoints clipped to the
    pixel-center rectangle and to forward camera rays. A vanishing point may
    appear as an endpoint limit, not a finite-depth axis point.
    """
    K = _validate_intrinsic(intrinsic)
    rotation = _validate_rotation(R0)
    xmax, ymax = _extent("width", width), _extent("height", height)
    if (isinstance(signed_radius, (bool, np.bool_))
            or not isinstance(signed_radius, (int, float, np.integer, np.floating))):
        raise ValueError("signed_radius must be finite and real")
    try:
        radius = float(signed_radius)
    except OverflowError as error:
        raise ValueError("signed_radius must be finite and real") from error
    if not math.isfinite(radius):
        raise ValueError("signed_radius must be finite and real")
    if radius == 0.0:
        return _unavailable("degenerate_zero_radius")

    center_cam = -math.copysign(1.0, radius) * rotation[:, 0]
    direction_cam = rotation[:, 2]
    plane = np.cross(center_cam, direction_cam)
    fx, fy, cx, cy = map(float, (K[0, 0], K[1, 1], K[0, 2], K[1, 2]))
    # l = K^(-T) (center_cam × direction_cam), for the same zero-skew
    # pinhole projection as the factor.
    a, b = float(plane[0]) / fx, float(plane[1]) / fy
    image_normal = math.hypot(a, b)
    if image_normal == 0.0:
        return _unavailable("line_at_infinity")
    if not math.isfinite(image_normal):
        return _unavailable("nonfinite_projection")
    a, b = a / image_normal, b / image_normal
    c = float(plane[2]) / image_normal - a * cx - b * cy
    if not math.isfinite(c):
        return _unavailable("nonfinite_projection")
    if a < 0.0 or (a == 0.0 and b < 0.0):
        a, b, c = -a, -b, -c
    line = (a or 0.0, b or 0.0, c or 0.0)

    if direction_cam[2] == 0.0 and center_cam[2] < 0.0:
        return _unavailable("behind_camera", line)
    clipped = _clip_line(line, xmax, ymax)
    if clipped is None:
        return _unavailable("out_of_frame", line)

    # For a camera ray d=((x-cx)/fx,(y-cy)/fy,1), remove the component of
    # center_cam along the axis: p·(center_cam + lambda*dir)=||p||² > 0.
    # Hence the depth of intersection is positive iff p·d > 0.
    perpendicular = center_cam - direction_cam * (
        float(center_cam @ direction_cam) / float(direction_cam @ direction_cam)
    )
    px, py, pz = map(float, perpendicular)

    def forward_value(pixel: Pixel) -> float:
        x, y = pixel
        return px * ((x - cx) / fx) + py * ((y - cy) / fy) + pz

    first, last = clipped
    v0, v1 = forward_value(first), forward_value(last)
    if not math.isfinite(v0) or not math.isfinite(v1):
        return _unavailable("nonfinite_projection", line)
    if max(v0, v1) <= 0.0:
        return _unavailable("no_forward_projection_in_frame", line)
    if min(v0, v1) < 0.0:
        s = max(abs(v0), abs(v1))
        fraction = (abs(v0) / s) / (abs(v0) / s + abs(v1) / s)
        boundary = (
            (1.0 - fraction) * first[0] + fraction * last[0],
            (1.0 - fraction) * first[1] + fraction * last[1],
        )
        if v0 < 0.0:
            first = boundary
        else:
            last = boundary
    if first == last:
        return _unavailable("no_forward_projection_in_frame", line)
    if first > last:
        first, last = last, first
    return ScrewLine("available", None, line, (first, last))
