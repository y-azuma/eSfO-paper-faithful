import copy
import hashlib
import json

import pytest

from scripts.check_fig7_metric_control import BACK, FRONT, check


def _reports():
    front, back = copy.deepcopy(FRONT), copy.deepcopy(BACK)
    front.update(input_identity_sha256="a" * 64, artifacts={"views": {"sha256": "b" * 64}})
    back["frontend_identity"] = {
        "input_identity_sha256": "a" * 64, "views_sha256": "b" * 64, "unit": "ms",
        "metric_units_per_us": 0.001, "summary_sha256": hashlib.sha256(
            json.dumps(front, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
    }
    return front, back


def _save(root, front, back):
    (root / "frontend").mkdir()
    (root / "backend").mkdir()
    (root / "frontend/summary.json").write_text(json.dumps(front), encoding="utf-8")
    (root / "backend/backend_summary.json").write_text(json.dumps(back), encoding="utf-8")


def test_control_accepts_attested_frontend_and_complete_verified_zero(tmp_path):
    _save(tmp_path, *_reports())
    check(tmp_path)


@pytest.mark.parametrize("target,path,bad", [
    ("front", ("archived_ms_arrays_exact",), 1),
    ("front", ("unit",), "us"),
    ("back", ("pair_stats", "verified", "recorded_pairs"), 0),
    ("back", ("pair_stats", "raw", "max_rows_per_pair"), 11),
    ("back", ("first_failure", "detail_code"), "mapper_error"),
    ("back", ("frontend_identity", "summary_sha256"), "f" * 64),
])
def test_control_rejects_drift_or_incomplete_verification(tmp_path, target, path, bad):
    front, back = _reports()
    part = front if target == "front" else back
    for key in path[:-1]:
        part = part[key]
    part[path[-1]] = bad
    _save(tmp_path, front, back)
    with pytest.raises(ValueError):
        check(tmp_path)
