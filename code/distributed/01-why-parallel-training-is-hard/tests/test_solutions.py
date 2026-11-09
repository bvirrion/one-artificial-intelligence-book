"""Every number the solutions print, recomputed along the printed path."""
import math
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/distributed/solutions/01-why-parallel-training-is-hard.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)  # without the generated links
sys.path.insert(0, str(HERE / "exercises"))
import budget as b  # noqa: E402


def r(x, n):
    return f"{round(x, n):.{n}f}"


def test_exercise_1():
    assert r(120 / 70, 2) == "1.71" and r(120 / 70 / 2, 2) == "0.86" and r(120 / 50, 2) == "2.40" and r(120 / 50 / 4, 2) == "0.60"
    sigma = 2 * 70 / 120 - 1
    assert r(sigma, 3) == "0.167" and math.isclose(120 * (sigma + (1 - sigma) / 4), 45)
    assert r((4 / 2.4 - 1) / 3, 3) == "0.222"
    assert "$\\sigma = (4/2.4 - 1)/3 = 0.222$" in SOL


def test_exercise_2():
    assert r(1 / (0.05 + 0.95 / 16), 2) == "9.14" and r(1 / (0.05 + 0.95 / 1000), 1) == "19.6"
    workers = 0.95 / (1 / 16 - 0.05)
    assert math.isclose(workers, 76) and r(16 / 76, 2) == "0.21"


def test_exercise_6_prediction():
    got = [(59 + 40 / k) / (27 + 40 / k) for k in (5, 10, 50)]
    assert [r(x, 1) for x in got] == ["1.9", "2.0", "2.2"]


def test_exercise_7():
    assert r(15.1e15 / (512 * 39e12), 3) == "0.756"


def test_exercise_8_from_the_script():
    out = subprocess.run([sys.executable, str(HERE / "exercises" / "jitter.py")], capture_output=True, text=True,
                         timeout=60, check=True).stdout
    last = out.splitlines()[-1].split()
    assert last[0] == "1024" and last[1] == "1.1626" and last[2] == "1.1862" and last[3] == "0.860"
    assert "$1.163\\mu$ at $P = 1\\,024$, against $1.186\\mu$" in SOL


def test_problem():
    one = b.S + b.P1
    assert r(b.S / one, 4) == "0.0311"
    assert r(one / b.t_none(4), 2) == "3.66" and r(one / b.t_none(1000), 1) == "31.2" and r(one / b.S, 1) == "32.2"
    assert r(1000 - 999 * b.S / one, 0) == "969"
    pl = math.sqrt(b.P1 / b.C)
    assert r(pl, 2) == "5.94" and r(b.t_lin(pl), 1) == "18.0" and r(one / b.t_lin(pl), 2) == "3.03"
    assert r(b.t_lin(1000), 0) == "1500" and r(one / b.t_lin(1000), 3) == "0.036" and round(b.t_lin(1000) / one) == 27
    assert r(one / b.t_lin(6) / 6, 2) == "0.51" and r(one / b.t_lin(7) / 7, 2) == "0.43"
    pg = b.P1 * math.log(2) / b.C
    assert r(pg, 1) == "24.5" and r(b.t_log(pg), 1) == "10.8" and r(one / b.t_log(pg), 2) == "5.07"
    assert r(one / b.t_log(24), 2) == "5.07"
    half_c = b.P1 * math.log(2) / (b.C / 2)
    assert r(half_c, 1) == "49.0" and r(one / b.t_log(half_c, c=b.C / 2), 2) == "7.82"
    assert r((b.S / 2 + b.P1) / b.t_log(pg, s=b.S / 2), 2) == "5.42"
    assert r(one / (b.S + b.C), 1) == "17.1"
    assert r(b.t_log(1), 1) == "54.7" and r(pg * b.t_log(pg), 0) == "264" and r(1000 * b.t_log(1000), 0) == "16702"
    totals = {k: k * 1000 / b.t_log(1000 // k) for k in (1, 10, 40, 100, 1000)}
    assert [r(totals[k], 0) for k in (1, 10, 40, 100, 1000)] == ["60", "820", "3709", "8345", "18282"]
    assert r(one / b.t_log(pg) / pg, 2) == "0.21"
    assert r(one / b.t_log(8) / 8, 2) == "0.53" and r(one / b.t_log(9) / 9, 2) < "0.50"
    assert r(one / b.t_log(8), 2) == "4.27" and r(b.t_log(pg) / b.t_log(8), 2) == "0.84"
    for text in ("$S(4) = 54.7/(1.7 + 13.25) = 3.66$", "$P^\\ast = p\\ln 2/c = 53 \\times 0.693/1.5 = 24.5$",
                 "18\\,282 for $k = 1\\,000$", "with a speedup of 4.27, which is 84\\,\\% of the best"):
        assert text in SOL, text


def test_interview_3():
    sigma = 2 / 1.8 - 1
    assert r(sigma, 3) == "0.111" and r(1 / (sigma + (1 - sigma) / 4), 1) == "3.0"
