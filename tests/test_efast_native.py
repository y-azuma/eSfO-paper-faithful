"""Confirm the compiled eFAST loop does not change the frozen detector."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from esfo.audit_fixtures import build_efast_oracle_events
from esfo.data import EventSequence
from esfo.efast import CIRCLE3, CIRCLE4, EFastDetector, native_available


pytestmark = pytest.mark.skipif(not native_available(), reason="compiled eFAST not built")


def _assert_same_state(native: EFastDetector, python: EFastDetector) -> None:
    # Compare exact state, not just current decisions: untouched -inf and
    # timestamps (including signed zero) can influence subsequent calls.
    np.testing.assert_array_equal(native.sae.view(np.uint64), python.sae.view(np.uint64))


def _detect_both(native: EFastDetector, python: EFastDetector, events: tuple) -> np.ndarray:
    expected = python.detect(*events)
    actual = native.detect(*events)
    assert actual.dtype == expected.dtype == np.bool_
    np.testing.assert_array_equal(actual, expected)
    _assert_same_state(native, python)
    return actual


@pytest.mark.parametrize("outside_ring", ["inner", "outer"])
def test_wraparound_arcs_use_strict_ties_and_same_timestamp_input_order(outside_ring: str) -> None:
    center = np.array([7, 7])
    inner, outer = center + CIRCLE3, center + CIRCLE4
    # Seed both rings at one age, except for the disjoint newest arcs below.
    xy = np.vstack((inner, outer, inner[[-1, 0, 1]], outer[[-1, 0, 1, 2]]))
    t = np.r_[np.full(36, -9.0), np.full(7, -3.0)]
    xa, ya = xy.T
    outside = inner[8] if outside_ring == "inner" else outer[10]
    x = np.r_[xa, outside[0], center[0], center[0], outside[0], center[0]]
    y = np.r_[ya, outside[1], center[1], center[1], outside[1], center[1]]
    t = np.r_[t[:36], np.nextafter(-3.0, -np.inf), t[36:], -3.0, -3.0, -3.0, -3.0]
    # Insert the one-ULP-older outside event before the arc and shift its
    # position in the coordinate/polarity arrays to the same row.
    order = np.r_[np.arange(36), 43, np.arange(36, 43), np.arange(44, 48)]
    p = np.r_[np.zeros(45, dtype=np.int8), 1, 0, 0]
    python = EFastDetector(15, 15, implementation="python")
    native = EFastDetector(15, 15, implementation="native")
    mask = _detect_both(native, python, (t, x[order], y[order], p[order]))
    # Older by one ULP passes. Opposite polarity has no ring. A disjoint
    # equal-time outside event appears between the first and last queries.
    assert mask[[44, 45, 47]].tolist() == [True, False, False]


def _read_only_negative_stride(a: np.ndarray) -> np.ndarray:
    buffer = np.zeros(2 * len(a), dtype=a.dtype)
    strided = buffer[::-2]
    strided[:] = a
    assert not strided.flags.c_contiguous
    strided.setflags(write=False)
    return strided


def test_native_matches_stateful_chunks_borders_and_strided_event_arrays() -> None:
    rng = np.random.default_rng(12_891)
    count = 4_000
    width, height = 17, 11
    t_ms = np.cumsum(rng.integers(0, 4, count)).astype(np.float64) * 0.125 - 20
    coords_x = rng.integers(0, width, size=count, dtype=np.int16)
    coords_y = rng.integers(0, height, size=count, dtype=np.int32)
    polarities = rng.integers(0, 2, size=count).astype(np.bool_)
    # Force a positive query after the random trace, with the arc updates
    # spanning two different calls to the stateful detector.
    pulse = np.array([8, 5]) + np.vstack((CIRCLE3[:3], CIRCLE4[:4], [0, 0]))
    t_ms = np.r_[t_ms, t_ms[-1] + np.arange(1, 9)]
    coords_x = np.r_[coords_x, pulse[:, 0].astype(coords_x.dtype)]
    coords_y = np.r_[coords_y, pulse[:, 1].astype(coords_y.dtype)]
    polarities = np.r_[polarities, np.ones(8, dtype=np.bool_)]
    arrays = tuple(_read_only_negative_stride(a) for a in (t_ms, coords_x, coords_y, polarities))

    python = EFastDetector(width, height, implementation="python")
    native = EFastDetector(width, height, implementation="native")
    checkpoint = (0, 11, 11, 91, 553, 1031, count + 3, len(t_ms))
    actual = np.concatenate([
        _detect_both(native, python, tuple(a[first:last] for a in arrays))
        for first, last in zip(checkpoint[:-1], checkpoint[1:], strict=True)
    ])
    python_once = EFastDetector(width, height, implementation="python")
    np.testing.assert_array_equal(actual, python_once.detect(*arrays))
    _assert_same_state(native, python_once)
    inner = (coords_x >= 4) & (coords_x < width - 4) & (coords_y >= 4) & (coords_y < height - 4)
    assert actual[-1]
    assert not np.any(actual[~inner])
    native.reset()
    python.reset()
    assert np.all(np.isneginf(native.sae))
    _assert_same_state(native, python)


def test_native_matches_unaligned_time_array_and_signed_zero() -> None:
    t_ms = np.ndarray(3, dtype=np.float64, buffer=bytearray(25), offset=1)
    t_ms[:] = [-1.0, -0.0, 0.0]
    assert not t_ms.flags.aligned
    python = EFastDetector(15, 15, implementation="python")
    native = EFastDetector(15, 15, implementation="native")
    _detect_both(native, python, (t_ms, np.array([3, 4, 4]), np.array([3, 4, 4]), np.array([1, 0, 1])))
    assert np.signbit(native.sae[0, 4, 4])
    assert not np.signbit(native.sae[1, 4, 4])


@pytest.mark.parametrize(("argument", "bad_value"), [
    (0, np.array([0.0, np.inf])),
    (0, np.array([0.0, np.nan])),
    (0, np.array([2.0, 1.0])),
    (0, np.array(["0", "1"])),
    (1, np.array([7.0, 7.5])),
    (1, np.array([[7], [7]])),
    (1, np.array([7, -1])),
    (2, np.array([7, 15])),
    (2, np.array([7], dtype=np.uint64)),
    (2, np.array([7])),
    (3, np.array([0, 2])),
    (3, np.array([0.0, 1.0])),
])
def test_native_preserves_python_input_validation_before_state_mutation(argument, bad_value) -> None:
    arrays = [np.array([0.0, 1.0]), np.array([7, 7]), np.array([7, 8]), np.array([0, 1])]
    arrays[argument] = bad_value
    errors = []
    for implementation in ("python", "native"):
        detector = EFastDetector(15, 15, implementation=implementation)
        detector.detect(np.array([-2.0]), np.array([7]), np.array([7]), np.array([1]))
        before = detector.sae.view(np.uint64).copy()
        with pytest.raises((TypeError, ValueError)) as error:
            detector.detect(*arrays)
        errors.append((type(error.value), str(error.value)))
        np.testing.assert_array_equal(detector.sae.view(np.uint64), before)
    assert errors[1] == errors[0]


def test_native_auto_and_python_match_the_pinned_external_efast_oracle() -> None:
    manifest = json.loads((Path(__file__).parent / "fixtures" / "efast_upstream_oracle.json").read_text())
    events = EventSequence.from_arrays(*build_efast_oracle_events(), width=240, height=180)
    events = events.to_relative_ms()
    python = EFastDetector(240, 180, implementation="python")
    native = EFastDetector(240, 180, implementation="auto")
    assert python.implementation == "python"
    assert native.implementation == "native"
    mask = _detect_both(native, python, (events.t_ms, events.x, events.y, events.p))
    assert mask.size == manifest["event_count"]
    assert np.count_nonzero(mask) == manifest["corner_count"]
    assert hashlib.sha256(np.packbits(mask, bitorder="little").tobytes()).hexdigest() == manifest["mask_sha256"]
