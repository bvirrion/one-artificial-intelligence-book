"""lab.runcache: once, locked, quiet, and pinned. Commands here are small Python scripts, so a real subprocess runs."""
import json
import os
import subprocess
import sys
import textwrap

import pytest
import torch
from lab.runcache import atomic_json, atomic_save, cache_dir, cached_run, fingerprint


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("LAB_CACHE", str(tmp_path))
    return tmp_path


def script(tmp_path, body):
    path = tmp_path / "job.py"
    path.write_text(textwrap.dedent(body))
    return [sys.executable, str(path)]


WRITES = """
    import json, os, sys, time
    from pathlib import Path
    cache = Path(os.environ["LAB_CACHE"])
    with open(cache / "runs.txt", "a") as f:
        f.write("run\\n")
    print("this line goes to the log")
    print("and this one too", file=sys.stderr)
    time.sleep(0.2)
    (cache / "job.json").write_text(json.dumps({
        "threads": os.environ["OMP_NUM_THREADS"], "kernel": os.environ["ATEN_CPU_CAPABILITY"], "nice": os.nice(0)}))
"""


def test_cache_dir_follows_the_environment(cache):
    assert cache_dir() == cache


def test_runs_once_pinned_and_niced(cache, monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "8")
    command = script(cache, WRITES)
    assert cached_run("job", command, outputs=(".json",)) == cache
    cached_run("job", command, outputs=(".json",))
    assert (cache / "runs.txt").read_text() == "run\n"
    report = json.loads((cache / "job.json").read_text())
    assert report == {"threads": "1", "kernel": "avx2", "nice": 19}


def test_nothing_reaches_the_callers_streams(cache, capfd):
    cached_run("job", script(cache, WRITES), outputs=(".json",))
    out, err = capfd.readouterr()
    assert out == "" and err == ""
    log = (cache / "job.log").read_text()
    assert "this line goes to the log" in log and "and this one too" in log


def test_a_second_caller_waits_and_does_not_run_again(cache):
    command = script(cache, WRITES)
    caller = (f"from lab.runcache import cached_run; cached_run('job', {command!r}, outputs=('.json',))")
    callers = [subprocess.Popen([sys.executable, "-c", caller], env=os.environ) for _ in range(3)]
    assert [c.wait(timeout=60) for c in callers] == [0, 0, 0]
    assert (cache / "runs.txt").read_text() == "run\n"


def test_a_failed_run_raises_with_its_log_and_can_be_retried(cache):
    bad = script(cache, "print('the reason'); raise SystemExit(3)")
    with pytest.raises(RuntimeError, match="the reason"):
        cached_run("job", bad, outputs=(".json",))
    cached_run("job", script(cache, WRITES), outputs=(".json",))
    assert (cache / "job.json").exists()


def test_a_run_that_exits_clean_without_results_raises(cache):
    with pytest.raises(RuntimeError, match="results incomplete"):
        cached_run("job", script(cache, "pass"), outputs=(".json",))


def test_all_outputs_are_needed(cache):
    (cache / "job.pt").write_text("half of a pair")
    command = script(cache, WRITES)
    cached_run("job", command, outputs=(".json",))
    (cache / "job.json").unlink()
    cached_run("job", command, outputs=(".pt", ".json"))
    assert (cache / "runs.txt").read_text() == "run\nrun\n"


def test_atomic_writes_leave_only_the_final_file(tmp_path):
    atomic_save({"a": torch.ones(2)}, tmp_path / "w.pt")
    atomic_json({"a": 1}, tmp_path / "w.json")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["w.json", "w.pt"]
    assert torch.load(tmp_path / "w.pt", weights_only=True)["a"].sum() == 2
    assert json.loads((tmp_path / "w.json").read_text()) == {"a": 1}


def test_a_write_that_dies_leaves_no_final_file(tmp_path):
    with pytest.raises(TypeError):
        atomic_json({"a": object()}, tmp_path / "w.json")
    assert not (tmp_path / "w.json").exists()


def test_fingerprint_sees_bytes_and_values(tmp_path):
    f = tmp_path / "f"
    f.write_bytes(b"one")
    a = fingerprint(f, 1)
    assert a == fingerprint(f, 1) and len(a) == 12
    assert a != fingerprint(f, 2)
    f.write_bytes(b"two")
    assert a != fingerprint(f, 1)
