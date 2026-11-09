"""What the chapter claims, on small runs: this is what CI checks. Ports 29740-29769 only, through the step files, one
test at a time; every file goes into pytest's tmp_path or a TemporaryDirectory, which are removed. Timings are tolerant."""
import ast
import os
import random
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

from lab.supervise import Heartbeat, RestartPolicy, Watchdog, rendezvous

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


def run(step, timeout=300):
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    return subprocess.run([sys.executable, str(HERE / "steps" / step)], capture_output=True, text=True, check=True,
                          timeout=timeout, env=env).stdout


def loop(path, steps, slow, freeze=None, from_thread=False, seed=0):
    """A training loop in a thread: steps of 10 ms, some of `slow` seconds (seeded), and a freeze at step `freeze`."""
    rng, beat, progress, stop = random.Random(seed), Heartbeat(path), {"step": 0}, threading.Event()

    def body():
        for step in range(steps):
            progress["step"] = step
            if not from_thread:
                beat.beat(step)
            if step == freeze:
                stop.wait()
                return
            time.sleep(slow if rng.random() < 0.2 else 0.01)

    def liar():
        while not stop.is_set():
            beat.beat(progress["step"])
            time.sleep(0.02)

    threads = [threading.Thread(target=body, daemon=True)] + ([threading.Thread(target=liar, daemon=True)]
                                                                 if from_thread else [])
    for t in threads:
        t.start()
    return threads[0], stop


def first_alarm(dog, seconds):
    start = time.monotonic()
    while time.monotonic() - start < seconds:
        if dog.silent():
            return time.monotonic() - start
        time.sleep(0.02)
    return None


def test_watchdog_catches_a_frozen_loop_in_bounded_delay(tmp_path):
    body, stop = loop(tmp_path / "beat.json", 1_000, slow=0.1, freeze=30)
    dog = Watchdog([tmp_path / "beat.json"], limit=0.5, grace=5)
    noticed = first_alarm(dog, 10)
    stop.set()
    body.join()
    assert noticed is not None and noticed < 30 * 0.1 + 0.5 + 1.0  # every step before the freeze, the limit, slack


def test_watchdog_spares_a_slow_healthy_loop(tmp_path):
    body, stop = loop(tmp_path / "beat.json", 40, slow=0.25)
    dog = Watchdog([tmp_path / "beat.json"], limit=0.6, grace=5)
    alarms = []
    while body.is_alive():
        alarms += dog.silent()
        time.sleep(0.02)
    assert alarms == []


def test_a_beat_from_a_thread_fools_freshness_but_not_progress(tmp_path):
    stale = load("s05_heartbeat.py")["stale"]
    stops = [loop(tmp_path / f"beat-{r}.json", 1_000, slow=0.01, freeze=5, from_thread=True, seed=r)[1] for r in range(2)]
    dog = Watchdog([tmp_path / f"beat-{r}.json" for r in range(2)], limit=0.5, grace=5)
    seen_by_freshness = []
    start = time.monotonic()
    while time.monotonic() - start < 1.5:
        seen_by_freshness += stale(str(tmp_path), 0.5)[0]
        dog.silent()
        time.sleep(0.02)
    silent = dog.silent()
    for stop in stops:
        stop.set()
    time.sleep(0.1)  # the threads see the event and stop writing
    assert seen_by_freshness == []  # the mutant: a beat from a thread must fail the frozen-loop test
    assert silent == [0, 1]


def test_grace_before_the_first_beat(tmp_path):
    dog = Watchdog([tmp_path / "never.json"], limit=0.05, grace=0.5)
    time.sleep(0.2)
    assert dog.silent() == []
    time.sleep(0.4)
    assert dog.silent() == [0]


def test_backoff_and_budget_arithmetic():
    plain = RestartPolicy(5, base=1, cap=8, jitter=0)
    assert [plain.next_delay(a) for a in range(6)] == [1, 2, 4, 8, 8, None]
    policy, again = RestartPolicy(8, 10, 600, seed=0), RestartPolicy(8, 10, 600, seed=0)
    drawn = [policy.next_delay(a) for a in range(8)]
    assert drawn == [again.next_delay(a) for a in range(8)]
    assert all(0 <= d <= min(600, 10 * 2**a) for a, d in enumerate(drawn))
    half = RestartPolicy(3, 10, 600, jitter=0.5, seed=1)
    assert all(5 * 2**a <= half.next_delay(a) <= 10 * 2**a for a in range(3))


def member(root, hint, q):
    q.put((hint,) + rendezvous(root, hint, 2, 3, 0.3))


def test_rendezvous_numbers_a_generation_and_sends_latecomers_on(tmp_path):
    import multiprocessing as mp

    ctx = mp.get_context("fork")
    q = ctx.Queue()
    first = [ctx.Process(target=member, args=(tmp_path, h, q)) for h in (5, 2, 9)]
    for p in first:
        p.start()
    got = sorted(q.get(timeout=20) for _ in first)
    assert got == [(2, 0, 3, 0), (5, 1, 3, 0), (9, 2, 3, 0)]  # max_world reached: closed at once, ranks by hint
    late = [ctx.Process(target=member, args=(tmp_path, h, q)) for h in (7, 1)]
    for p in late:
        p.start()
    got = sorted(q.get(timeout=20) for _ in late)
    assert got == [(1, 0, 2, 1), (7, 1, 2, 1)]  # the next generation, closed by the timeout at the minimum
    for p in first + late:
        p.join()


def test_a_restart_with_no_load_fails_the_progress_test():
    def wasted(text):
        return int(re.search(r"steps computed: ([\d,]+)", text)[1].replace(",", "")) - 300

    good, bad = run("s04_resume.py"), run("s03_from_zero.py")
    assert wasted(good) <= 3 * 50  # each failure may repeat at most one save interval
    assert wasted(bad) > 3 * 50  # the mutant: it repeats everything
    # Both reach the weights of a run with no failure, whatever their fingerprint on this processor (f21c2b945fe8 on
    # the laptop).
    final = [re.findall(r"weights ([0-9a-f]{12})", text) for text in (good, bad, run("s01_torchrun.py"))]
    assert all(len(f) == 1 for f in final) and final[0] == final[1] == final[2]


def test_shrink_continues_on_three_workers_within_rounding():
    text = run("s12_shrink.py")
    losses = [float(x) for x in re.findall(r"loss (\d+\.\d+)", text)]
    weights = re.findall(r"weights (\w{12})", text)
    assert "3 workers, 8 sequences each, start at step 100" in text
    assert len(losses) == 2 and abs(losses[0] - losses[1]) < 1e-3
    assert weights[0] != weights[1]  # an elastic run is not expected to match bit for bit
