"""The numbers the solutions quote, recomputed by the exercise scripts."""
import math
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/distributed/solutions/15-slurm.tex").read_text(encoding="utf8").split())
TEX = " ".join((ROOT / "parts/distributed/15-slurm.tex").read_text(encoding="utf8").split())
sys.path.insert(0, str(HERE / "exercises"))
import segments  # noqa: E402


def script(*words, cwd=HERE):
    env = {**os.environ, "OMP_NUM_THREADS": "1", "PATH": f"{Path(sys.executable).parent}:{os.environ['PATH']}"}
    return subprocess.run(list(words), capture_output=True, text=True, env=env, cwd=cwd, timeout=600).stdout


def test_times():
    text = script(sys.executable, "exercises/times.py")
    assert "--time=10              600 s" in text and "--time=0:10             10 s" in text
    assert "--time=2-12        216,000 s" in text
    assert "asks for 600 seconds" in SOL and "216\\,000 seconds" in SOL


def test_pipe():
    text = script("bash", "exercises/pipe.sh")
    assert "without pipefail: 0" in text and "with pipefail: 1" in text and "unbound variable" in text


def test_queue_orders():
    text = script(sys.executable, "exercises/queue_orders.py")
    assert "a, c, b: waits a 0 s, c 0 s, b 58 s; all done at 90 s" in text
    assert "c moved ahead by hand: waits a 0 s, c 0 s, b 59 s" in text
    assert "\\texttt{b} waits 58 seconds instead of 59; everything ends at 90 seconds instead of 100" in SOL


def test_segments():
    rows = {limit: segments.plan(720, limit, 0.25, 1 / 6, 2) for limit in (24, 48, 72)}
    assert [n for n, _, _ in rows.values()] == [31, 16, 11]
    assert [round(w / 24, 1) for _, w, _ in rows.values()] == [33.0, 31.5, 31.0]
    n, wall, useful = rows[24]
    assert round(useful, 2) == 23.58 and round(wall) == 793
    assert round(n * (0.25 + 1 / 6) + (n - 1) * 2) == 73 and (n - 1) * 2 == 60
    assert "60 of those 73 extra hours" in SOL and "$\\lceil 720 / 23.58 \\rceil = 31$" in SOL
    assert math.ceil(21 * 24 / (48 - 0.25 - 1 / 6)) == 11 and "about eleven here" in SOL


def test_lead():
    text = script(sys.executable, "lead.py", cwd=HERE / "exercises")
    for printed in ("lead  130.0 s, simulated P(lost save) 0.00955", "lead  189.5 s, simulated P(lost save) 0.00103",
                    "lead  258.8 s, simulated P(lost save) 0.00010", "the default lead of 60 s: P(lost save) 0.220",
                    "a lead from the mean save, 47.3 s: P(lost save) 0.386", "31 segments, 32.84 days",
                    "lead 189.5 s, 24-hour limit: 31 segments, 32.89 days"):
        assert printed in text
    assert round(math.log(60 / 40) / 0.5, 2) == 0.81 and round(40 * math.exp(0.125), 1) == 45.3
    assert round(31 * (189.5 - 60) / 60) == 67 and round(0.22 * 30, 1) == 6.6 and round(0.001 * 30, 2) == 0.03
    for quoted in ("130.0 seconds", "189.5 for", "258.8 for", "0.00955, 0.00103 and 0.00010", "loses 0.386",
                   "32.84 days", "32.89 days", "about 67 minutes", "some 6.6 lost saves", "0.03 lost saves", "0.81"):
        assert quoted in SOL, quoted


def test_chain():
    text = script(sys.executable, "exercises/chain.py")
    assert "paging: training failed" in text and "evaluate.sh    PD      1  (DependencyNeverSatisfied)" in text


def test_signal_without_b_and_without_srun():
    text = script("bash", "exercises/no_b.sh")
    assert "TIMEOUT" in text and "warned" not in text
    assert "The run ends TIMEOUT and nobody is warned" in SOL


def test_exit_138():
    import signal
    assert 128 + signal.SIGUSR1 == 138 and "status 138" in TEX and "$128 + 10 = 138$" in SOL
