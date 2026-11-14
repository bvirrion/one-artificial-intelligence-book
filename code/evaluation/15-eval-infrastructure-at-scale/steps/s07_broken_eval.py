import tempfile

from graders import checks_suite
from jobs import atomic, evaluate
from lab.harness import exact
from matrix import suites
from store import connect, dashboard, ingest

broken = checks_suite()
cells = suites() + [broken, broken.replace(name="exact.mixed.41", grader=exact())]
jobs = [(c, s, k) for c in range(12) for s in (40, 41) for k in range(2)]
with tempfile.TemporaryDirectory() as folder:
    db = connect(f"{folder}/results.db")
    evaluate(folder, jobs, atomic, cells=cells)
    ingest(db, folder)
    rows = dashboard(db)
for name in ("checks.mixed.40", "exact.mixed.41"):
    print(f"{name:16}", " ".join(f"{m:.2f}" for _, s, _, m, _ in rows if s == name))
