"""Mechanically separate, explicitly non-reference sensitivity execution."""

from __future__ import annotations

from dataclasses import dataclass

from .config import FrontendConfig, REFERENCE_FRONTEND, reference_mismatches
from .data import EventSequence, RelativeEventSequence
from .frontend import FrontendResult, _run_frontend_unchecked


@dataclass(frozen=True)
class ExperimentalFrontendResult:
    evidence_class: str
    reference_mismatches: tuple[str, ...]
    result: FrontendResult


def _require_sensitivity(config: FrontendConfig) -> tuple[str, ...]:
    mismatches = tuple(reference_mismatches(config))
    if not mismatches:
        raise ValueError("experimental runner requires a non-reference setting")
    return mismatches


def run_frontend_sensitivity(
    events: RelativeEventSequence,
    config: FrontendConfig,
) -> ExperimentalFrontendResult:
    if (config.timestamp_scale_us_to_ms
            != REFERENCE_FRONTEND.timestamp_scale_us_to_ms):
        raise ValueError(
            "timestamp-scale sensitivity requires raw EventSequence input"
        )
    mismatches = _require_sensitivity(config)
    return ExperimentalFrontendResult(
        "Experimental", mismatches, _run_frontend_unchecked(events, config),
    )


def run_frontend_raw_sensitivity(
    events: EventSequence,
    config: FrontendConfig,
) -> ExperimentalFrontendResult:
    """Vary only the front-end metric time, not physical Eq. (4) windows."""
    mismatches = _require_sensitivity(config)
    physical_events = events.to_relative_ms()
    if config.timestamp_scale_us_to_ms == REFERENCE_FRONTEND.timestamp_scale_us_to_ms:
        result = _run_frontend_unchecked(physical_events, config)
    else:
        metric_events = events.to_relative_ms(config.timestamp_scale_us_to_ms)
        result = _run_frontend_unchecked(metric_events, config, physical_events=physical_events)
    return ExperimentalFrontendResult("Experimental", mismatches, result)


__all__ = [
    "ExperimentalFrontendResult", "run_frontend_raw_sensitivity",
    "run_frontend_sensitivity",
]
