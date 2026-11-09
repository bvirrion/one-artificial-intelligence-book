"""What the chapter claims about the atomic save, the counting stream and the restart test, on small cases: CI checks
this."""
import ast
import io
import multiprocessing
from collections import Counter
from pathlib import Path

import torch
from lab.shards import write_shards

HERE = Path(__file__).resolve().parents[1]
STEPS = HERE / "steps"


def defs(step, *names, **given):
    """The imports and the named functions and constants of a step, without its pipeline; `given` is set first."""
    tree = ast.parse((STEPS / step).read_text(encoding="utf8"))

    def named(target):
        return getattr(target, "id", "") in names or any(getattr(e, "id", "") in names for e in getattr(target, "elts", []))

    keep = [n for n in tree.body if isinstance(n, ast.Import | ast.ImportFrom)
            or (isinstance(n, ast.FunctionDef | ast.ClassDef) and n.name in names)
            or (isinstance(n, ast.Assign) and any(named(t) for t in n.targets))]
    namespace = {"__name__": "steps", **given}
    exec(compile(ast.Module(keep, []), step, "exec"), namespace)  # noqa: S102
    return namespace



def test_a_save_killed_halfway_tears_the_file_in_place_and_not_through_a_rename(tmp_path):
    ns = defs("s10_atomic.py", "plain_save", "atomic_save")
    for save, survives in ((ns["plain_save"], False), (ns["atomic_save"], True)):
        path = tmp_path / f"{save.__name__}.pt"
        torch.save({"step": 100}, path)
        buffer = io.BytesIO()
        torch.save({"step": 200, "w": torch.zeros(50_000)}, buffer)
        data = buffer.getvalue()
        child = multiprocessing.get_context("fork").Process(target=save, args=(data, path, len(data) // 2))
        child.start()
        child.join()
        assert child.exitcode == 9
        try:
            loaded = torch.load(path)["step"] == 100
        except Exception:  # noqa: BLE001 -- any failure to read is a torn file
            loaded = False
        assert loaded is survives


class Tok:
    def encode(self, text):
        return [ord(c) % 50 for c in text]


def test_the_counting_stream_counts_each_window_that_reaches_a_batch(tmp_path):
    docs = [("a", str(i), "x" * 900 + str(i)) for i in range(20)] + [("b", str(i), "y" * 900) for i in range(10)]
    manifest = write_shards(docs, tmp_path, 4096, Tok())
    ns = defs("s07_cursor_lost.py", "Counting")
    stream = ns["Counting"](manifest, manifest.domains(), seed=1, buffer=8)
    stream.read = Counter()
    for _ in range(10):
        stream.batch(16, 4)
    assert sum(stream.read.values()) == 40 and all(n == 1 for n in stream.read.values())


def test_the_thread_setups_differ_only_in_their_environment():
    setups = defs("s11_threads.py", "SETUPS")["SETUPS"]
    assert setups["1 thread"] == setups["1 thread, again"] == {"OMP_NUM_THREADS": "1"}
    assert setups["1 thread, no vector kernels"]["ATEN_CPU_CAPABILITY"] == "default"
