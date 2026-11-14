"""Ch. 15's result store: every graded record in SQLite, keyed by the checkpoint's digest, the
suite's fingerprint, the harness version and the item; jobs whose records are all there are
not run again."""
import json
import sqlite3
from pathlib import Path

from jobs import SHARD

SCHEMA = """CREATE TABLE IF NOT EXISTS records (model TEXT, suite_fp TEXT, harness INTEGER,
  item TEXT, ckpt INTEGER, suite TEXT, shard INTEGER, reply TEXT, score REAL,
  PRIMARY KEY (model, suite_fp, harness, item))"""


def connect(path):
    db = sqlite3.connect(path)
    db.execute(SCHEMA)
    return db


def ingest(db, folder):
    """Every complete shard file in a folder, one transaction per shard."""
    for path in sorted(Path(folder).glob("shard-*.json")):
        rows = json.loads(path.read_text(encoding="utf8"))
        with db:
            db.executemany("INSERT OR IGNORE INTO records VALUES (:model, :suite_fp, "
                           ":harness, :item, :ckpt, :suite, :shard, :reply, :score)", rows)


def missing(db, jobs, models, cells, harness):
    """The jobs whose 25 records are not all in the store under their full key."""
    out = []
    for c, s, k in jobs:
        key = (models[c], cells[s].fingerprint(), harness, k)
        (n,) = db.execute("SELECT COUNT(*) FROM records WHERE model=? AND suite_fp=? AND "
                          "harness=? AND shard=?", key).fetchone()
        if n != SHARD:
            out.append((c, s, k))
    return out


def dashboard(db):
    """One number per checkpoint and suite fingerprint, with its count of items."""
    return db.execute("SELECT ckpt, suite, suite_fp, AVG(score), COUNT(*) FROM records "
                      "GROUP BY model, suite_fp ORDER BY ckpt, suite").fetchall()
