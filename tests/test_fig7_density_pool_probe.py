"""Test-only synthetic data; never open a public dataset from this module."""
import numpy as np
import pytest

from esfo.audit_fixtures import build_efast_oracle_events
from esfo.colmap import Calibration, iter_pair_matches
from esfo.data import EventSequence
from esfo.frontend import DensityFilterResult
from esfo.metric_scale_frontend import evaluate_frontend
from esfo.topspin_worker import _read_views
from scripts.run_fig7_density_pool import make_frontend, polarity_scores


def test_one_arm_keeps_mask_and_backend_handoff(tmp_path):
    events = EventSequence.from_arrays(*build_efast_oracle_events(), width=240, height=180)
    cal = Calibration(220, 200, 120, 90, .12, -.01, .002, -.001, .001)
    control = evaluate_frontend(events, cal, "ms", tmp_path / "raw")
    control["input_identity_sha256"] = "test_fixture"
    dst = tmp_path / "candidate"
    candidate = make_frontend(events, cal, dst, "test_fixture", control)
    assert candidate["corner_mask_sha256"] == control["corner_mask_sha256"]
    assert candidate["density_kept_corner_count"] != control["density_kept_corner_count"]
    groups = candidate["density_score_by_polarity"].values()
    assert sum(g["candidate_count"] for g in groups) == candidate["corner_count"]
    assert sum(g["kept_count"] for g in groups) == candidate["density_kept_corner_count"]
    oracle = list(iter_pair_matches(_read_views(dst / "views.npz")))
    assert len(oracle) == candidate["expected_positive_raw_pairs"]
    assert sum(len(pair.matches) for pair in oracle) == candidate["expected_raw_correspondence_rows"]
    with pytest.raises(ValueError, match="control invariant differs: corner_mask_sha256"):
        make_frontend(events, cal, tmp_path / "bad", "test_fixture",
                      {**control, "corner_mask_sha256":"different"})
    assert not (tmp_path / "bad").exists()


def test_polarity_report_excludes_noncorners_and_handles_absent_polarity():
    result = DensityFilterResult([1,3,4], [1.,2.,3.], [2.,2.,2.], [False,True,True], [3,4])
    groups = polarity_scores(result, np.array([0,1,0,1,1]))
    assert groups["1"]["threshold_used"] == groups["1"]["computed_score_mean"] == 2.
    assert groups["1"]["kept_count"] == 2 and groups["1"]["candidate_count"] == 3
    assert groups["0"]["candidate_count"] == groups["0"]["kept_count"] == 0
    assert groups["0"]["threshold_used"] is None and groups["0"]["score_percentiles"] is None
