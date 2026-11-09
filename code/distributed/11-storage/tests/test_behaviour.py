"""What the chapter claims, on small runs: this is what CI checks. No test here reads a timing. No test opens a port."""
import ast
import multiprocessing as mp
import os
from pathlib import Path

import pytest
from lab.objectstore import LocalObjectStore

HERE = Path(__file__).resolve().parents[1]


def load(step, **override):
    """A step's definitions and the code before its last definition."""
    tree = ast.parse((HERE / "steps" / step).read_text(encoding="utf8"))
    last = max(i for i, n in enumerate(tree.body) if isinstance(n, ast.FunctionDef | ast.ClassDef))
    tree.body = tree.body[: last + 1]
    space = {"__name__": step}
    exec(compile(tree, step, "exec"), space)
    space.update(override)
    return space


def test_store_semantics(tmp_path):
    store = LocalObjectStore(tmp_path)
    store.put("a/b", b"old")
    store.put("a/b", b"new")
    assert store.get("a/b") == b"new" and store.get("a/b", 1, 3) == b"ew"
    store.put("a", b"x")
    assert store.list("a/") == ["a/b"] and store.list("a") == ["a", "a/b"] and store.list("b") == []
    store.delete("a/b")
    store.delete("a/b")  # not an error
    with pytest.raises(KeyError):
        store.get("a/b")
    assert not any(p.is_dir() for p in tmp_path.iterdir())  # flat: a slash never makes a directory


def test_put_is_all_or_nothing(tmp_path, monkeypatch):
    store = LocalObjectStore(tmp_path)
    store.put("k", b"old")

    def crash(*args):
        raise OSError("the node died before the replace")

    monkeypatch.setattr(os, "replace", crash)
    with pytest.raises(OSError):
        store.put("k", b"new bytes")
    monkeypatch.undo()
    assert store.get("k") == b"old" and store.list("") == ["k"]


def claim(root, how, start, won):
    store = LocalObjectStore(root, latency=0.005)
    start.wait()
    if how(store, "COMMIT", b"x"):
        with won.get_lock():
            won.value += 1


def race(root, how, writers=6):
    ctx = mp.get_context("fork")
    start, won = ctx.Barrier(writers), ctx.Value("i", 0)
    procs = [ctx.Process(target=claim, args=(root, how, start, won)) for _ in range(writers)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    return won.value


def test_put_if_absent_is_exclusive_across_processes(tmp_path):
    for i in range(5):
        assert race(tmp_path / str(i), LocalObjectStore.put_if_absent) == 1


def test_mutant_check_then_put_lets_several_win(tmp_path):
    check_then_put = load("s08_conditional.py")["check_then_put"]
    assert race(tmp_path, check_then_put) > 1


def test_copy_then_delete_leaves_a_half_moved_prefix(tmp_path):
    move = load("s07_no_rename.py")["move"]
    store = LocalObjectStore(tmp_path)
    for r in range(4):
        store.put(f"staging/100/r{r}", bytes([r]))

    class Dies:
        """Stands for the semaphores: the mover dies after its second copy."""

        copies = 0

        def release(self):
            Dies.copies += 1
            if Dies.copies == 2:
                raise SystemExit

        def acquire(self):
            pass

    with pytest.raises(SystemExit):
        move(tmp_path, "staging/100/", "ckpt/100/", Dies(), Dies())
    assert len(store.list("staging/100/")) == 4 and store.list("ckpt/100/") == ["ckpt/100/r0", "ckpt/100/r1"]


def test_pfs_model_at_one_client_is_the_arithmetic():
    space = load("s09_pfs.py")
    for k in (1, 2, 4, 8, 16):
        assert space["read_time"](1, k) == max(1 / k, 1 / 4)
    assert space["read_time"](32, 16) == 2.0  # every server holds exactly 2 GB


def test_storm_threshold_and_no_waste_below_it():
    restart = load("s10_storm.py")["restart"]
    done, restarts, served, wasted = restart(100, 20, 0.5)  # 100 x 20 x 0.2 ms = 0.4 s of work, under 0.5 s
    assert (done, restarts, served, wasted) == (100, 0, 2_000, 0)
    done, restarts, served, wasted = restart(150, 20, 0.5, horizon=5.0)  # 0.6 s of work, over 0.5 s
    assert done == 0 and restarts > 0 and wasted > 0


def test_bill_arithmetic():
    space = load("s11_bill.py")
    assert space["storage_cost"](51_200) == pytest.approx(51_200 * 0.0208)
    assert space["storage_cost"](100_000) == pytest.approx(51_200 * 0.0208 + 48_800 * 0.019968)
    b = space["bill"](10 * 2**20, 2**20, 3)
    assert b["objects"] == 10 and b["writes"] == pytest.approx(10 * 0.05 / 1e4) and b["reads"] == pytest.approx(30 * 0.004 / 1e4)
