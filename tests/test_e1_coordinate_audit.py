"""Negative controls for the read-only E1 coordinate audit."""

from contextlib import closing
from pathlib import Path
import sqlite3

import numpy as np
import pytest

from esfo.colmap import IndexedView, undistort_points


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts import audit_topspin_distorted_fixture
    return audit_topspin_distorted_fixture


def _view(xy):
    return IndexedView(1, 1, 30.0, "window_000001.png", np.arange(len(xy)), xy)


def test_classifies_material_raw_even_with_a_corrected_positive_control(audit):
    lattice = np.array([[150, 100], [520, 340], [320, 240]])
    corrected = undistort_points(lattice, audit.CALIBRATION)
    mixture = _view(np.stack((corrected[0], lattice[1], corrected[2], [55.2, 44.9])))
    report = audit.classify_keypoints((mixture,), np.stack((lattice, lattice)))
    assert report["total"] == 4
    assert [report[key] for key in ("corrected_only", "raw_only", "both", "neither")] == [1] * 4
    assert report["material_corrected"] == report["material_raw"] == report["material_raw_only"] == 1
    real = audit.classify_keypoints((_view(corrected),), np.stack((lattice, lattice)))
    assert real["material_corrected"] == 2 and real["material_raw"] == 0


def test_sqlite_check_includes_all_rows_and_requires_exact_float32_coordinates(audit, tmp_path):
    database = tmp_path / "features.db"
    points = np.array([[99.9, 0.31], [27.0, 111.0]])
    with closing(sqlite3.connect(database)) as conn, conn:
        conn.execute("CREATE TABLE keypoints(image_id, rows, cols, data)")
        conn.execute("INSERT INTO keypoints VALUES (1, 2, 2, ?)", (points.astype("<f4").tobytes(),))
    assert audit.verify_colmap_keypoints(database, (_view(points),)) == 2
    with pytest.raises(ValueError, match="feature coordinates differ"):
        audit.verify_colmap_keypoints(database, (_view(points[::-1]),))
    with pytest.raises(ValueError, match="zip"):
        audit.verify_colmap_keypoints(database, ())
