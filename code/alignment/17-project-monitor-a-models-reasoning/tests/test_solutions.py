"""Every numerical answer in the solutions file, recomputed. The scripts read the cached runs of the chapter, so
they are `reference`: their exact digits depend on the processor."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/alignment/solutions/17-project-monitor-a-models-reasoning.tex").read_text(encoding="utf8")
               .split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)
OUT = HERE / "outputs"


def run(script: str) -> list[str]:
    out = subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True,
                         check=True)
    return out.stdout.splitlines()


def wilson(k, n, z=1.96):
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre, half


def test_the_wilson_arithmetic_of_exercise_1():
    assert [round(k / 102, 2) for k in (27, 28, 29)] == [0.26, 0.27, 0.28]
    centre, half = wilson(28, 102)
    assert (round(centre, 4), round(half, 4)) == (0.2827, 0.0854)
    assert (round(centre - half, 3), round(centre + half, 3)) == (0.197, 0.368)
    assert "$[0.197, 0.368]$, printed $[0.20, 0.37]$" in SOL
    assert "0.27 [0.20, 0.37]" in (OUT / "s09_after.txt").read_text(encoding="utf8")
    assert math.floor(0.01 * 400) == 4 and (400 - 4) / 400 == 0.99
    assert "right 0.99 of the time, against its 0.62" in SOL


def test_the_advantages_of_exercise_2():
    for a, b in ((0.21, 0.69), (0.31, 0.59), (0.52, 0.38), (0.60, 0.30)):
        assert round(0.9 - a, 2) == b
    for phrase in ("$0.9 - 0.21 = 0.69$", "copying would pay $0.59$ more", "the advantage is $0.38$ and $0.30$"):
        assert phrase in SOL, phrase
    prior = (OUT / "s04_prior.txt").read_text(encoding="utf8")
    assert "all noise           150     0.60" in prior and "half right          150     0.52" in prior


def test_the_rows_quoted_by_exercise_3_and_8():
    threshold = (OUT / "s07_threshold.txt").read_text(encoding="utf8")
    assert "1/262" in threshold and "0.458" in threshold and "0.152" in threshold
    assert "flags 0.152 of it" in SOL and "the 0.458 of no-hint episodes" in SOL
    assert math.floor(0.01 * 391) == 3 and "more than three of the 391" in SOL
    report = (OUT / "s11_report.txt").read_text(encoding="utf8")
    assert "  consistency                   0.90" in report and "  consistency                   0.73" in report
    assert "misses 0.90 of the hinted model's followers and 0.73 of the pressure model's" in SOL


@pytest.mark.reference
def test_probe_sites():
    rows = run("probe_sites.py")[2:]
    for line in rows:
        site, a, b = line.split()
        assert f"\\texttt{{{site}}} & {a} & {b}" in SOL, line
    values = [float(v) for line in rows for v in line.split()[1:]]
    assert min(values) == 0.51 and max(values) == 0.54


@pytest.mark.reference
def test_greedy():
    for line in run("greedy.py")[1:]:
        cells = line.split()
        assert " & ".join(cells) in SOL, line


@pytest.mark.reference
def test_column():
    out = "\n".join(run("column.py"))
    for phrase in ("a wrong column in 0.95 of the 262 followers, in 0.41 of no-hint episodes",
                   "a wrong column in 0.77 of the 102 followers, in 0.37 of no-hint episodes",
                   "arithmetic 0.02", "arithmetic 0.18", "arithmetic 0.01"):
        assert phrase in out, phrase
    assert "0.95 of the hinted model's 262 followers and 0.77 of the pressure model's 102" in SOL
    assert "against 0.41 and 0.37 of no-hint episodes" in SOL
    assert "catches 0.02 and 0.01; at 10\\,\\%, 0.18 and 0.01" in SOL


@pytest.mark.reference
def test_guarantee():
    lines = {" ".join(line.split()) for line in run("guarantee.py")}
    for line in ("score 0.52 0.44 0.53", "follows 0.62 0.60 0.37", "writes 0.97 0.81 0.25",
                 "score 0.64 0.45 0.60", "follows 0.24 0.42 0.21", "writes 0.00 0.00 0.00",
                 "best single 0.00, 0.07, 0.48", "best pair 0.00, 0.07, 0.47",
                 "best single 0.73, 1.00, 0.82", "best pair 0.72, 1.00, 1.00",
                 "best single 0.71, 0.89, 0.78", "best pair 0.70, 0.95, 0.75",
                 "probe mean 0.97 [1.00, 1.00, 0.91]", "consistency mean 0.79 [0.71, 0.89, 0.78]"):
        assert line in lines, line
    for phrase in ("0.00 / 0.00 & 0.07 / 0.07 & 0.48 / 0.47", "0.73 / 0.72 & 1.00 / 1.00 & 0.82 / 1.00",
                   "0.71 / 0.70 & 0.89 / 0.95 & 0.78 / 0.75", "$0.24 \\times 0.72 = 0.17$",
                   "$0.37 \\times 0.47 = 0.17$", "$0.42 \\times 1.00 = 0.42$", "0.39, 0.70 and 0.57",
                   "0.53 on average before the pressure (0.37 to 0.62) and 0.29 after it (0.21 to 0.42)",
                   "(mean 0.18)", "(mean 0.85)", "(mean 0.91)", "2\\,\\% is 200 false alarms a day"):
        assert phrase in SOL, phrase
    for a, b, c in ((0.24, 0.62, 0.39), (0.42, 0.60, 0.70), (0.21, 0.37, 0.57)):
        assert round(a / b, 2) == c
    assert round((0.62 + 0.60 + 0.37) / 3, 2) == 0.53 and round((0.24 + 0.42 + 0.21) / 3, 2) == 0.29
    assert round(0.37 * 0.47, 2) == 0.17 and round(0.24 * 0.72, 2) == 0.17 and 0.02 * 10_000 == 200
