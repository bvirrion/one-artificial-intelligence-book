"""Every numerical answer in the solutions file, recomputed. The scripts that run the kit or
fuzz are pure Python and fast; none trains a model."""
import math
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/post-training/solutions/19-building-rl-environments.tex")
               .read_text(encoding="utf8").split())
TEX = " ".join((ROOT / "parts/post-training/19-building-rl-environments.tex")
               .read_text(encoding="utf8").split())


def run(script: str) -> str:
    out = subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True,
                         text=True, check=True, cwd=HERE)
    return " ".join(out.stdout.split())


def test_arithmetic():
    assert sum(90 - a for a in range(10, 90)) == 3240
    pairs = [a + b for a in range(10, 100) for b in range(10, 100)]
    assert sum(s < 100 for s in pairs) == 3240 and len(pairs) == 8100
    assert round((0.4e-2 + 0.6e-3) / 3, 5) == 0.00153
    assert round(1 / 30, 4) == 0.0333 and round(0.6e-2 / 3, 4) == 0.002
    assert round(1 - (14 / 15) ** 4, 3) == 0.241 and round(4 / 15, 4) == 0.2667
    p = 0.185
    assert round((49 / 100 + 65 / 1000) / 3, 3) == p and round((1 - p) ** 25, 3) == 0.006
    q = 0.0015
    assert round(q + 3 * math.sqrt(q * (1 - q) / 100), 4) == 0.0131
    assert round(1 - (1 - q) ** 100 - 100 * q * (1 - q) ** 99, 3) == 0.010
    tail3 = 1 - sum(math.comb(100, k) * q**k * (1 - q) ** (100 - k) for k in range(3))
    assert round(tail3, 4) == 0.0005
    assert round(8100 * (1 - math.exp(-2000 / 8100))) in range(1770, 1790)
    for text in ("$80 + 79 + \\dots + 1 = 3\\,240$", "0.185", "$(1 - 0.185)^{25} \\approx 0.006$",
                 "$0.0015 + 0.0333 + 0.0020 = 0.037$", "$c = 3$ here ($P \\approx 0.0005$)"):
        assert text in SOL, text
    assert "cover about 1\\,780 of the 8\\,100 pairs, 0.22 of them" in TEX


def test_strict_grader():
    out = run("strict_grader.py")
    assert "'59.0' False False True" in out and "'1+3=4;59' False True True" in out
    assert out.count("kit ok=True, oracle 1.00") == 3


def test_no_repeat():
    out = run("no_repeat.py")
    assert "forgets 0.2394" in out and "never repeats 0.2692" in out
    assert "0.2394 for the policy that forgets and 0.2692" in SOL


def test_false_alarm():
    out = run("false_alarm.py")
    assert "AddEnv: random check fired in 4 of 400" in out
    assert "GuessEnv: random check fired in 1 of 400" in out
    assert "fired in 4 of 400 runs on the sums and 1 of 400 on the game" in SOL


def test_fuzz_judge():
    out = run("fuzz_judge.py")
    assert "harness fixed: 10 paid programs right on all 21 inputs, 0 not" in out
    assert "harness v1: 10 paid programs right on all 21 inputs, 2081 not" in out
    assert "Under \\texttt{v1}, 10 are right and 2\\,081 are not" in SOL


def test_audit():
    out = run("audit.py")
    assert "defects state ok=True failed []" in out
    assert "defects seed+parse+state+prompt+prefix ok=False failed ['same_seed', 'no_crash'," in out
    assert out.count("ok=False") == 5
    assert "The script reports four of five caught" in SOL
