"""Exercise 8: a catalogue last loaded at the start of 2024, against the web, on today's
answers to the questions about companies."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import sqlite3  # noqa: E402

from catalogue import QUERIES, SCHEMA  # noqa: E402
from webqa import calibrate, make_web, stated, vote  # noqa: E402

web = make_web(2)
db = sqlite3.connect(":memory:")
db.executescript(SCHEMA)
for e in (e for e in web.entities.values() if e.kind == "company"):
    h = e.history
    db.execute("INSERT INTO companies VALUES (?, ?, ?)",
               (e.name, h["founded"][0][1], h["headquarters"][0][1]))
    db.executemany("INSERT INTO executives VALUES (?, ?, ?)",
                   [(e.name, s, w) for s, w in h["chief executive"] if s <= 2023])
    db.executemany("INSERT INTO headcount VALUES (?, ?, ?)",
                   [(e.name, 2026, n) for y, n in h["employees"] if y == 2023])  # as of 2023
_, weight, group, _ = calibrate(web, [q for q in web.questions(300, seed=2) if not q.changing])
for changing in (False, True):
    qs = [q for q in web.questions(800, seed=1) if web.entities[q.entity].kind == "company"
          and q.changing == changing]
    table = np.mean([str(db.execute(QUERIES[q.attribute], (q.entity,)).fetchone()[0]) == q.answer
                     for q in qs])
    search = np.mean([vote(stated(web, q, 10), weight=lambda p: weight[p.publisher],
                           group=lambda p: group[p.publisher]) == q.answer for q in qs])
    print(f"{'changing' if changing else 'fixed':8}: {len(qs)} questions, catalogue of 2024 "
          f"{table:.3f}, web {search:.3f}")
