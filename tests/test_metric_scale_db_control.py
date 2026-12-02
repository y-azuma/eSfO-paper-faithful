import shutil
import sqlite3

import pytest

from scripts import check_fig7_metric_db as gate


@pytest.fixture
def db_pair(tmp_path, monkeypatch):
    archived, arm = tmp_path / "archive", tmp_path / "ms"
    old = archived / "work/03_colmap_execute"
    new = arm / "backend/work/03_colmap_execute"
    front = archived / "work/02_frontend"
    for p in (old, new, front):
        p.mkdir(parents=True)
    (front / "frontend.json").write_text("{}")
    (old / "all_pairs.txt").write_text("window_000001.png window_000002.png\n1 2\n\n")
    db = old / "database.db"
    with sqlite3.connect(db) as conn:
        conn.executescript("CREATE TABLE matches (pair_id INTEGER PRIMARY KEY AUTOINCREMENT,rows,data);"
                           "INSERT INTO matches (pair_id,rows,data) VALUES(2,1,x'00'),(8,2,x'0102')")
    for f in old.iterdir():
        shutil.copyfile(f, new / f.name)
    monkeypatch.setattr(gate, "_PIN", {name: gate._sha((front if name == "frontend.json" else old)/name)
                                      for name in gate._PIN})
    return arm, archived, new


def test_control_read_only_physical_or_logical(db_pair):
    arm, archived, new = db_pair
    assert gate.check(arm, archived)["mode"] == "bytewise_sha256"
    with sqlite3.connect(new / "database.db") as db:
        db.execute("PRAGMA page_size=8192")
        db.execute("VACUUM")
    before = gate._sha(new / "database.db")
    report = gate.check(arm, archived)
    assert not report["database_file_bytes_equal"]
    assert report["logical_scan_rows_by_table"] == {"matches": 2, "sqlite_sequence": 1}
    assert gate._sha(new / "database.db") == before


@pytest.mark.parametrize("change,error", [
    ("UPDATE matches SET data=x'0304' WHERE pair_id=8", "logical data differ"),
    ("UPDATE matches SET rows=CAST(rows AS REAL) WHERE pair_id=8", "logical data differ"),
    ("DELETE FROM matches WHERE pair_id=8", "logical data differ"),
    ("ALTER TABLE matches ADD COLUMN extraneous", "schemas differ"),
])
def test_equal_counts_or_compatible_python_types_do_not_mask_changes(db_pair, change, error):
    arm, archived, new = db_pair
    with sqlite3.connect(new / "database.db") as db:
        db.execute(change)
    with pytest.raises(ValueError, match=error):
        gate.check(arm, archived)


def test_pins_importer_bytes_and_terminal_only(db_pair):
    arm, archived, new = db_pair
    sidecar = new / "database.db-wal"
    sidecar.touch()
    with pytest.raises(ValueError, match="sidecars"):
        gate.check(arm, archived)
    sidecar.unlink()
    (new / "all_pairs.txt").write_text("changed")
    with pytest.raises(ValueError, match="importer file differs"):
        gate.check(arm, archived)
    (archived / "work/02_frontend/frontend.json").write_text("changed")
    with pytest.raises(ValueError, match="committed hashes"):
        gate.check(arm, archived)
