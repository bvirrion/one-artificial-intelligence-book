"""A new file: the acceptance test of the chapter's opening, five checks, each a function of the runs' records.
`accept` runs them on a fresh root; the tests run it smaller, and against platforms broken on purpose."""
import shutil
import tempfile
from pathlib import Path

from lab import researchkit, tracker
from lab.runcache import ROOT
from s02_queue import intervals, most_at_once

LIMIT = 4


def check_launch(root, ids):
    records = [tracker.load_run(root, i) for i in ids]
    done = [r for r in records if r["status"] == "finished" and r["result"]["ranks_agree"]]
    return len(done) == len(ids), f"{len(done)} of {len(ids)} runs finished, every rank with the same weights"


def check_queue(root, ids):
    asked = sum(tracker.load_run(root, i)["config"]["world"] for i in ids)
    peak = most_at_once(intervals(root, ids))
    return asked > LIMIT >= peak, f"{asked} processes asked for, at most {peak} at once, limit {LIMIT}"


def check_restart(root, plain, killed):
    c = tracker.load_run(root, killed)["config"]
    saved = c["kill_at"] // c["save_every"] * c["save_every"]  # the last checkpoint before the kill
    rows, _ = tracker.read_lines(Path(root) / killed / "attempts.jsonl")
    lines, _ = tracker.read_lines(Path(root) / killed / "metrics.jsonl")
    again = sorted(r["step"] for r in lines if r["attempt"] == 2 and "loss" in r)
    same = tracker.load_run(root, plain)["result"]["digest"] == tracker.load_run(root, killed)["result"]["digest"]
    ok = bool(same and len(rows) == 2 and again and again[0] > saved)
    weights = "same" if same else "other"
    return ok, f"killed at step {c['kill_at']}, resumed after step {saved}, {weights} weights"


def check_reproduce(root, run_id):
    report = researchkit.reproduce(root, run_id)
    return report.same and not report.differences, ("same bytes" if report.same else "other bytes") + \
        f", {len(report.differences)} fields of the record differ"


def check_planted(root, ids, planted):
    rows = researchkit.compare(root, ids + [planted])
    row = next(r for r in rows if planted in r["ids"])
    return "other data" in row["flags"], f"the run on changed data: {'; '.join(row['flags']) or 'not flagged'}"


def accept(root, steps=60, save_every=10, kill_at=37):
    root = Path(root)
    corpus = root / "corpus.txt"
    shutil.copy(ROOT / researchkit.RunConfig.data, corpus)
    small = {"steps": steps, "save_every": save_every, "data": str(corpus)}
    queue = researchkit.Queue(root, max_procs=LIMIT)
    plain = queue.submit(None, world=2, **small)
    killed = queue.submit(None, world=2, kill_at=kill_at, **small)
    ids = [plain, killed] + [queue.submit(None, seed=s, **small) for s in (1, 2)]
    queue.run()
    results = [("launch", *check_launch(root, ids)), ("queue", *check_queue(root, ids)),
               ("restart", *check_restart(root, plain, killed)), ("reproduce", *check_reproduce(root, plain))]
    corpus.write_text(corpus.read_text().lower())
    planted = researchkit.launch(None, root, seed=3, **small)
    return results + [("planted", *check_planted(root, ids, planted))]


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        results = accept(tmp)
        for name, ok, detail in results:
            print(f"{'PASS' if ok else 'FAIL'}  {name:10s} {detail}")
        print(f"{sum(ok for _, ok, _ in results)} of {len(results)} checks pass")
