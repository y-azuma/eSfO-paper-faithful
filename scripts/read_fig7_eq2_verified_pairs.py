"""Read the terminal SQLite DB without changing it; emit nonzero verified window pairs."""
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

path = Path(sys.argv[1]).resolve(strict=True)
with path.open("rb") as source:
    sha = hashlib.sha256(source.read()).hexdigest()
if sha != "379d49d0c0d8ddb31e0b73bc26aa9a7121e8bf33e55ddbaf1806fc4ed6600757":
    raise ValueError("wrong database for fixed Eq.(2) diagnosis")
if any(path.with_name(path.name + ext).exists() for ext in ("-wal", "-journal", "-shm")):
    raise ValueError("database not standalone")
db = sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)
db.execute("PRAGMA query_only=ON")
db.row_factory = sqlite3.Row
sql = """SELECT i.name AS window_a, j.name AS window_b, m.rows AS raw_rows, g.rows AS inlier_rows
FROM two_view_geometries AS g JOIN matches AS m USING(pair_id)
JOIN images AS i ON i.image_id=CAST(g.pair_id/2147483647 AS INTEGER)
JOIN images AS j ON j.image_id=g.pair_id%2147483647
WHERE g.rows>0 ORDER BY g.pair_id"""
try:
    print(json.dumps({"database_sha256": sha, "query": sql, "pairs": [dict(r) for r in db.execute(sql)]}, indent=2))
finally:
    db.close()
