"""Shared by the figure scripts: the steps' cached runs, loaded the way the steps load them."""
import contextlib
import io
import json
import runpy
import sys
from pathlib import Path

from lab.rl_stats import bootstrap_ci, iqm
from lab.runcache import cached_run, fingerprint

HERE = Path(__file__).resolve().parents[1]
LAB = HERE.parents[1] / "lab"
OUT = HERE.parents[2] / "figdata" / "reinforcement-learning" / HERE.name


def step_globals(step):
    """Run a step with its output thrown away (its runs come from the cache) and return its globals."""
    with contextlib.redirect_stdout(io.StringIO()):
        return runpy.run_path(str(HERE / "steps" / f"{step}.py"), run_name="__main__")


def pendulum_run(change=("", "", "")):
    """Five seeds of s10's Pendulum agent with one line changed, through the cache, as runs/pendulum.py writes them."""
    step, run = HERE / "steps" / "s10_pendulum.py", HERE / "runs" / "pendulum.py"
    above = step.read_text().rsplit("\n\n\n", 1)[0]
    stem = "rl13-pendulum-" + fingerprint(above, run, LAB / "rl_ppo.py", LAB / "rl_control.py", *change)
    cache = cached_run(stem, [sys.executable, str(run), str(step), stem, *change], (".json",))
    return json.loads((cache / f"{stem}.json").read_text())


def interval(xs):
    """Interquartile mean and its 95% bootstrap interval, as in chapter 8."""
    low, high = bootstrap_ci(xs)
    return iqm(xs), low, high


def write_rows(path, header, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    lines = [",".join(header)] + [",".join(str(x) if isinstance(x, str) else f"{x:.4g}" for x in row) for row in rows]
    path.write_text("\n".join(lines) + "\n")

