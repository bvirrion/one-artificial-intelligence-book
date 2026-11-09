"""Chapter 22: lab.tracker's round trip, queries and diffs; a torn last line skipped and repaired on resume; rows of
several ranks and attempts resolved; the capture changes when code or data change, and a mutant hash that leaves the
data out fails that test; identifiers never reused; lineage refuses a cycle; and a resumed real run logs the same
numbers as the run it continues."""
import inspect
import json
import sys
import tempfile
import types
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from lab import tracker  # noqa: E402


@pytest.fixture
def root():
    with tempfile.TemporaryDirectory() as tmp:
        yield tmp


def test_a_run_round_trips(root):
    run = tracker.start_run(root, "r", {"lr": 0.1, "nested": {"a": 1}}, code=[])
    for step in (0, 10):
        run.log(step, loss=1.0 - step / 100)
    run.finish()
    record = tracker.load_run(root, run.id)
    assert record["config"] == {"lr": 0.1, "nested": {"a": 1}} and record["status"] == "finished"
    metrics, torn = tracker.read_metrics(root, run.id)
    assert list(metrics) == [0, 10] and metrics[10]["loss"] == 0.9 and torn == 0
    events = [e["event"] for e in tracker.read_lines(Path(root) / "index.jsonl")[0]]
    assert events == ["started", "finished"]
    with pytest.raises(TypeError):
        run.log(20, loss=[1.0])


def test_queries_and_diffs(root):
    for name, lr in (("a", 1e-3), ("b", 3e-3), ("c", 3e-3)):
        tracker.start_run(root, name, {"lr": lr, "opt": {"beta": 0.9}}, code=[]).finish()
    assert [r["name"] for r in tracker.find_runs(root)] == ["a", "b", "c"]
    assert [r["name"] for r in tracker.find_runs(root, lr=3e-3)] == ["b", "c"]
    assert [r["name"] for r in tracker.find_runs(root, opt__beta=0.9, status="finished")] == ["a", "b", "c"]
    a, b = tracker.find_runs(root, name="a")[0], tracker.find_runs(root, name="b")[0]
    assert tracker.diff_runs(a, b) == {"config.lr": (1e-3, 3e-3)}


def test_a_torn_line_is_skipped_and_ended_on_resume(root):
    run = tracker.start_run(root, "t", {}, code=[])
    run.log(0, loss=1.0)
    with open(run.dir / "metrics.jsonl", "ab") as f:
        f.write(b'{"step": 1, "att')
    metrics, torn = tracker.read_metrics(root, run.id)
    assert list(metrics) == [0] and torn == 1
    again = tracker.start_run(root, "t", {}, run_id=run.id, resume=True)
    again.log(1, loss=0.5)
    metrics, torn = tracker.read_metrics(root, run.id)
    assert list(metrics) == [0, 1] and metrics[1]["attempt"] == 2 and torn == 1


def test_ranks_and_attempts_resolve(root):
    run = tracker.start_run(root, "r", {}, code=[])
    for rank in range(4):
        run.log(0, rank=rank, loss=float(rank))
    second = tracker.start_run(root, "r", {}, run_id=run.id, resume=True)
    second.log(0, rank=0, loss=10.0)
    run.log(0, rank=0, loss=99.0)  # the old attempt writes last
    metrics, _ = tracker.read_metrics(root, run.id, rank=0)
    assert metrics[0]["loss"] == 10.0
    assert tracker.read_metrics(root, run.id, rank=3)[0][0]["loss"] == 3.0


def test_an_existing_identifier_is_refused_unless_resuming(root):
    tracker.start_run(root, "first", {}, run_id="beef", code=[])
    with pytest.raises(FileExistsError):
        tracker.start_run(root, "second", {}, run_id="beef", code=[])
    assert tracker.start_run(root, "first", {}, run_id="beef", resume=True).attempt == 2
    ids = {tracker.start_run(root, "x", {}, code=[]).id for _ in range(50)}
    assert len(ids) == 50 and all(len(i) == 12 for i in ids)


def captures_a_data_change(module, root):
    data = Path(root) / "data.txt"
    data.write_text("a")
    first = module.start_run(root, "one", {}, data=[data], code=[]).record
    data.write_text("b")
    second = module.start_run(root, "two", {}, data=[data], code=[]).record
    return module.diff_runs(first, second) != {}


def test_the_capture_sees_code_and_data_and_the_mutant_does_not(root):
    script, helper = Path(root) / "s.py", Path(root) / "h.py"
    script.write_text("import h\n")
    helper.write_text("X = 1\n")
    before = tracker.file_hash([script, helper])
    helper.write_text("X = 2\n")
    assert tracker.file_hash([script, helper]) != before
    assert captures_a_data_change(tracker, root)
    source = inspect.getsource(tracker)
    old = '"data": file_hash(data),'
    assert source.count(old) == 1
    mutant = types.ModuleType("tracker_mutant")
    mutant.__file__ = tracker.__file__
    exec(compile(source.replace(old, '"data": file_hash(()),'), "tracker_mutant", "exec"), mutant.__dict__)
    with tempfile.TemporaryDirectory() as other:
        assert not captures_a_data_change(mutant, other)


def test_the_environment_names_no_person_or_host():
    env = tracker.capture_environment()
    assert set(env) == {"python", "torch", "numpy", "machine", "system", "cpus", "threads", "omp_num_threads"}
    import getpass
    import socket
    assert getpass.getuser() not in json.dumps(env) and socket.gethostname() not in json.dumps(env)


def test_lineage_follows_parents_and_refuses_a_cycle(root):
    a = tracker.start_run(root, "a", {}, code=[])
    b = tracker.start_run(root, "b", {}, code=[], parent=a.id)
    assert [name for _, name, _ in tracker.lineage(root, b.id)] == ["b", "a"]
    record = tracker.load_run(root, a.id)
    record["parent"] = b.id
    (Path(root) / a.id / "run.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="cycle"):
        tracker.lineage(root, b.id)


def test_a_resumed_real_run_repeats_its_steps_exactly(root):
    from s09_restart import CONFIG, attempt, file_order
    run = tracker.start_run(root, "restarted", {**CONFIG, "steps": 130})
    config = {**CONFIG, "steps": 130}
    import s09_restart
    s09_restart.CONFIG = config
    try:
        attempt(run, 0, stop_at=120)
        run = tracker.start_run(root, "restarted", config, run_id=run.id, resume=True)
        attempt(run, 100)
    finally:
        s09_restart.CONFIG = CONFIG
    lines = file_order(root, run.id)
    first = {s: t for s, t in reversed(lines)}
    metrics, _ = tracker.read_metrics(root, run.id)
    assert [s for s, _ in lines].count(110) == 2
    assert all(first[s] == metrics[s]["train"] for s in (100, 110))
