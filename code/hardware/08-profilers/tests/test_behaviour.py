"""What chapter 8's code claims on any machine: the flame-graph boxes follow from folded stacks,
the tracer writes a valid complete-event trace, the queue model charges queued work to the sync,
the folded-stack exercise is exact, and cProfile's call counts are exact."""
import cProfile
import json
import pstats
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from devicequeue import Queue  # noqa: E402
from flame import rectangles  # noqa: E402


def captured(stem):
    return (HERE / "outputs" / f"{stem}.txt").read_text(encoding="utf8").splitlines()[1:]


def run(path):
    return subprocess.run([sys.executable, path], cwd=HERE, capture_output=True, text=True,
                          check=True).stdout.splitlines()


def test_flame_boxes():
    boxes = rectangles({"a;b;c": 3, "a;b": 2, "a;d": 5})
    assert boxes == [(0, 0, 10, "a"), (1, 0, 5, "b"), (2, 0, 3, "c"), (1, 5, 5, "d")]


def test_tracer(tmp_path):
    import tracer
    with tracer.span("outer"), tracer.span("inner", k=1):
        pass
    tracer.save(tmp_path / "t.json")
    events = json.loads((tmp_path / "t.json").read_text())["traceEvents"]
    inner, outer = events[-2:]
    assert {e["ph"] for e in events} == {"X"} and inner["args"] == {"k": 1}
    assert outer["ts"] <= inner["ts"]
    assert inner["ts"] + inner["dur"] <= outer["ts"] + outer["dur"]


def test_queue_model():
    q = Queue(launch_us=5.0)
    for i in range(4):
        q.launch(f"k{i}", 50.0)
    q.sync("loss.item()")
    assert q.host == 205.0 and q.host_rows[-1] == (20.0, 205.0, "loss.item()")
    assert run("steps/s11_async_model.py") == captured("s11_async_model")


def test_exact_exercises():
    assert run("exercises/ex6_regimes.py")[3].endswith("device busy  99%, loss.item()  51%")
    assert run("exercises/ex7_graph.py") == ["40 launches: step  202 us, device busy  40%",
                                             "one graph  : step   90 us, device busy  89%"]
    rows = {r.split()[0]: r for r in run("exercises/ex3_folded.py")}
    assert "self 37.5%" in rows["mlp"] and "inclusive 45.0%" in rows["backward"]


def test_cprofile_counts_are_exact():
    import s01_program
    profiler = cProfile.Profile()
    profiler.enable()
    s01_program.bookkeeping()
    profiler.disable()
    calls = {k[2]: v[0] for k, v in pstats.Stats(profiler).stats.items()}
    assert calls["helper"] == s01_program.CALLS and calls["<genexpr>"] == s01_program.CALLS + 1
