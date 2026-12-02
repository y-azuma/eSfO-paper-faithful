"""Read-only Fig. 7 ms control: exact importer bytes and logical COLMAP database."""
import argparse
from contextlib import closing
import hashlib
from itertools import zip_longest
import json
from pathlib import Path
import sqlite3
import struct


# From the committed, original gate_e/figure7_diagnostic_terminal_20261202.json.
_PIN = {
    "frontend.json": "2e360c3d7adddac83ef6f375c36f3445c8439cc6801c83a0f3388b15df37b128",
    "all_pairs.txt": "9f5bdb995f6343d92add5882634e66372f750bd71ee6b50823601119b9ef5672",
    "database.db": "238fd60abdba36a69ddd3ef9c72dbd2616bcc02bb5739e6fcd8ae9fbbd1df35f",
}


def _sha(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"unavailable or symlinked file: {path}")
    h = hashlib.sha256()
    with path.open("rb") as src:
        for piece in iter(lambda: src.read(1 << 20), b""):
            h.update(piece)
    return h.hexdigest()


def _terminal(path):
    for suffix in ("-wal", "-shm", "-journal"):
        sidecar = path.with_name(path.name + suffix)
        if sidecar.exists() or sidecar.is_symlink():
            raise ValueError("SQLite comparison requires terminal databases without sidecars")


def _sql_name(name):
    return '"' + name.replace('"', '""') + '"'


def _row_key(row):
    # Distinguish INTEGER 1 from REAL 1.0 and compare BLOBs as bytes, not their
    # length. Float bit patterns are used (including signed zero).
    return tuple((type(v), struct.pack(">d", v) if type(v) is float else v) for v in row)


def _compare_sql(old, new):
    """Compare every table in deterministic order; never materialize a table."""
    with closing(sqlite3.connect(old.resolve().as_uri()+"?mode=ro&immutable=1", uri=True)) as a, \
         closing(sqlite3.connect(new.resolve().as_uri()+"?mode=ro&immutable=1", uri=True)) as b:
        for db in (a, b):
            db.execute("PRAGMA query_only=ON")
            db.execute("PRAGMA trusted_schema=OFF")
            db.execute("PRAGMA cache_size=-2048")
        sql = "SELECT type,name,tbl_name,sql FROM sqlite_master ORDER BY type,name"
        schema = list(a.execute(sql))  # fewer than a dozen objects in the pinned reference
        if list(b.execute(sql)) != schema:
            raise ValueError("COLMAP schemas differ")
        counts = {}
        sentinel = object()
        for typ, name, _, _ in schema:
            if typ != "table":
                continue
            table = _sql_name(name)
            columns = a.execute(f"PRAGMA table_info({table})").fetchall()
            key = [r[1] for r in sorted(columns, key=lambda r: r[5]) if r[5]]
            if not key:
                if name != "sqlite_sequence":
                    raise ValueError(f"not a known COLMAP table with a stable row key: {name}")
                key = ["name", "seq"]
            query = f"SELECT * FROM {table} ORDER BY " + ",".join(map(_sql_name, key))
            count = 0
            for left, right in zip_longest(a.execute(query), b.execute(query), fillvalue=sentinel):
                if left is sentinel or right is sentinel or _row_key(left) != _row_key(right):
                    raise ValueError(f"COLMAP logical data differ: {name}, sorted row {count+1}")
                count += 1
            counts[name] = count
        return counts


def check(arm, archived):
    oldwork = archived / "work"
    newcolmap = arm / "backend/work/03_colmap_execute"
    oldcolmap = oldwork / "03_colmap_execute"
    old = {name: (oldwork / "02_frontend" if name == "frontend.json" else oldcolmap) / name
           for name in _PIN}
    hashes = {name: _sha(path) for name, path in old.items()}
    if hashes != _PIN:
        raise ValueError("original Fig. 7 files no longer match committed hashes")
    pairs = _sha(newcolmap / "all_pairs.txt")
    if pairs != hashes["all_pairs.txt"]:
        raise ValueError("ms raw importer file differs from the archive")
    db = newcolmap / "database.db"
    _terminal(old["database.db"])
    _terminal(db)
    new_digest = _sha(db)
    identical_file = new_digest == hashes["database.db"]
    counts = None if identical_file else _compare_sql(old["database.db"], db)
    return {"schema": "esfo-fig7-metric-saved-data-parity-v1", "unit": "ms",
            "original_sha256": hashes, "ms_all_pairs_sha256": pairs, "ms_database_sha256": new_digest,
            "ms_raw_importer_bytes_equal": True, "database_file_bytes_equal": identical_file,
            "database_content_equal": True,
            "mode": "bytewise_sha256" if identical_file else "ordered_all_tables_schemas_types_and_values",
            "logical_scan_rows_by_table": counts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm_root", type=Path)
    parser.add_argument("archived_worker_root", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(check(args.arm_root, args.archived_worker_root), sort_keys=True))
    except (ValueError, OSError, sqlite3.Error) as error:
        parser.exit(1, f"Fig. 7 database parity not established: {error}\n")
