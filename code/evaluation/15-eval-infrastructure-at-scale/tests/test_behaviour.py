"""What ch. 15 relies on without a trained model: CI checks this. The matrix has its size, a
suite's fingerprint follows its version and items, the atomic writer leaves no shard when it
dies and a whole one when it does not, the naive writer leaves half, the store keys records
by digest, fingerprint and harness and finds missing jobs, and the sentinels catch the bug."""
import json
import multiprocessing as mp
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from graders import checks_suite, fixed_checks, four_checks, sentinels  # noqa: E402
from jobs import SHARD, all_jobs, append, atomic  # noqa: E402
from lab.harness import Item  # noqa: E402
from matrix import suites  # noqa: E402
from store import connect, dashboard, ingest, missing  # noqa: E402

ROWS = [{"ckpt": 0, "model": "m:abc", "suite": "s", "suite_fp": "fp1", "harness": 1, "shard": 0,
         "item": f"s-{i:04d}", "reply": "x", "score": float(i % 2)} for i in range(SHARD)]


def test_matrix_shape():
    cells = suites()
    assert len(cells) == 40 and all(len(s.items) == 50 for s in cells)
    assert len({s.fingerprint() for s in cells}) == 40
    assert cells[3].replace(version="2").fingerprint() != cells[3].fingerprint()
    assert len(all_jobs()) == 960


def _write(writer, folder, die):
    writer(folder, (0, 0, 0), ROWS, die)


def _run(writer, folder, die):
    p = mp.get_context("fork").Process(target=_write, args=(writer, folder, die))
    p.start()
    p.join()
    return p.exitcode


def test_atomic_writer(tmp_path):
    assert _run(atomic, tmp_path, (0, 0, 0)) == 1
    assert not (tmp_path / "shard-0-0-0.json").exists()
    assert _run(atomic, tmp_path, None) == 0
    assert len(json.loads((tmp_path / "shard-0-0-0.json").read_text())) == SHARD


def test_naive_writer_leaves_half(tmp_path):
    assert _run(append, tmp_path, (0, 0, 0)) == 1
    assert (tmp_path / "results.jsonl").read_text().count("\n") == SHARD // 2


def test_store_keys_and_missing(tmp_path):
    (tmp_path / "shard-0-0-0.json").write_text(json.dumps(ROWS))
    db = connect(tmp_path / "r.db")
    ingest(db, tmp_path)
    ingest(db, tmp_path)                                  # twice: no duplicates
    assert dashboard(db) == [(0, "s", "fp1", 0.48, SHARD)]

    class Cell:
        def fingerprint(self):
            return "fp1"

    assert missing(db, [(0, 0, 0), (0, 0, 1)], ["m:abc"], [Cell()], 1) == [(0, 0, 1)]
    assert missing(db, [(0, 0, 0)], ["m:abc"], [Cell()], 2) == [(0, 0, 0)]


def test_four_checks_and_sentinels():
    item = Item("a", "What is 2+3?", "5")
    assert four_checks(item, "5") == 0.25 and four_checks(item, "") == 0.25
    assert fixed_checks(item, "5") == 1.0 and fixed_checks(item, "") == 0.75
    assert sentinels(suites()[0]) == [0.0, 1.0]
    assert sentinels(checks_suite()) == [0.25, 0.25]
