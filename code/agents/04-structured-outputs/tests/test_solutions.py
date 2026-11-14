"""Every number in chapter 4's solutions: the arithmetic is recomputed, and the exercise scripts are run (all
seeded stand-ins, a few seconds) and checked for what the solutions quote; ex8 runs BASE and is a reference test."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
EXERCISES = HERE / "exercises"
SOL = " ".join((ROOT / "parts/agents/solutions/04-structured-outputs.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script):
    return subprocess.run([sys.executable, str(EXERCISES / script)], capture_output=True, text=True,
                          cwd=EXERCISES, check=True).stdout


def test_arithmetic():
    v, c = 0.959, 0.002
    assert round(1000 * (1 - v - c)) == 39 and "Only 39 replies are fixable and invalid" in SOL
    assert round(math.sqrt(39 * 0.49 * 0.51), 1) == 3.1 and round(3.1 / 1000, 3) == 0.003
    assert round(0.9820 - 0.9789, 4) == 0.0031
    assert [math.ceil(math.log(0.001 / 0.041) / math.log(1 - f)) for f in (0.3, 0.6, 0.9)] == [11, 5, 2]
    assert [f"{1 / f:.2f}" for f in (0.3, 0.6, 0.9)] == ["3.33", "1.67", "1.11"]
    calls = [1 + (1 - v - c) * sum((1 - f) ** k for k in range(3)) + c * 3 for f in (0.3, 0.6, 0.9)]
    assert [f"{x:.4f}" for x in calls] == ["1.0914", "1.0668", "1.0493"]
    # Part IV: 24 unparsed (cut 14, comma 10), 17 invalid (9 + 4 + 2 + 1 + 1 cancelled), 16 valid and wrong.
    assert 14 + 10 == 24 and 9 + 4 + 2 + 1 + 1 == 17 and 10 + 3 + 3 == 16 and 1000 - 24 - 17 - 16 == 943
    assert 24 + 17 - 2 == 39 and "943 of the 1\\,000 under the strict reader" in SOL
    assert round(1 - 0.4, 1) == 0.6 and "keeps the error 40\\,\\% of the time" in SOL


def test_ex1_ex2_ex3():
    out = run("ex1_messages.py")
    assert "'Unterminated string starting at' at char 122 of 126" in out
    assert "'Expecting value' at char 0 of 242" in out
    assert "'Expecting property name enclosed in double quotes' at char 187 of 188" in out
    out = run("ex2_integer.py")
    assert out.count("validate: valid") == 1 and "3.0   -> float 3.0" in out and "true  -> bool  True" in out
    out = run("ex3_pattern.py")
    assert out.count("loose True") == 4 and out.count("anchored True") == 3 and out.count("not a day") == 3


def test_ex4_ex5_ex6():
    out = run("ex4_rounds.py")
    lines = out.splitlines()
    gaps = [abs(float(a) - float(b)) for m, p in zip(lines[1::3], lines[2::3], strict=True)
            for a, b in zip(m.split()[1:], p.split()[1:], strict=True)]
    assert max(gaps) <= 0.0035 and "0.9820" in lines[1] and "0.9789" in lines[2]
    out = run("ex5_schema_fix.py")
    assert "as written      valid after 0-4 rounds 0.959 0.981 0.994 0.996 0.997" in out
    assert "with cancelled  valid after 0-4 rounds 0.960 0.983 0.996 0.998 0.999" in out
    out = run("ex6_resample.py")
    assert "resample: valid after 0-4 rounds 0.959 0.996 0.998 0.998 0.998" in out


def test_ex7():
    out = run("ex7_compile.py")
    states = [int(x) for x in re.findall(r"(\d+) states", out)]
    assert states == [13, 16, 20, 25, 31, 17, 21, 29, 45, 77, 19, 37, 73, 145]
    assert "13, 16, 20, 25 and 31 states" in SOL and "17, 21, 29, 45 and 77" in SOL and "19, 37, 73 and 145" in SOL


def test_problem():
    out = run("pb_nines.py")
    for f, r, m in (("0.3", 11, "1.0000"), ("0.6", 5, "0.9990"), ("0.9", 2, "0.9990")):
        assert f"fix {f}: {r} rounds for 0.999; measured on the fixable replies: {m}" in out
    for pred, meas in (("1.0914", "1.0880"), ("1.0668", "1.0660"), ("1.0493", "1.0490")):
        assert f"predicted {pred}, measured {meas}" in out and pred in SOL and meas in SOL
    assert "a = 233.9 tokens on average; a repair round b = 428.0" in out
    for tok, pct in (("39.1", "16.7"), ("28.6", "12.2"), ("21.1", "9.0")):
        assert f"about {tok} tokens per reply, {pct}%" in out and tok in SOL and pct in SOL


@pytest.mark.reference
def test_ex8():
    out = run("ex8_enum.py")
    for note, paid, refunded in (("paid", 47, 3), ("refunded", 45, 5), ("cancelled", 45, 5)):
        assert f"note says {note:9}: BASE writes paid {paid}, refunded {refunded}" in out, (note, out)
    assert "47 and 3 \\texttt{refunded}" in SOL and "45 and 5 for notes saying cancelled" in SOL
