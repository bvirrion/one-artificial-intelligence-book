"""Every numerical answer in the solutions file, recomputed. The scripts read chapter 6's dictionary and the cached
plants and audits, so they are `reference`: their exact digits depend on the processor."""
import csv
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/alignment/solutions/16-automated-alignment-research.tex").read_text(encoding="utf8")
               .split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script: str) -> list[str]:
    out = subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True,
                         check=True)
    return out.stdout.splitlines()


def wilson_upper(k, n, z=1.96):
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    return centre + z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)


def test_the_fisher_arithmetic_of_exercise_1():
    se = math.sqrt(2 / 97)
    assert round(se, 3) == 0.144 and round((1 - 0.81) * se, 3) == 0.027 and round((1 - 0.49) * se, 3) == 0.073
    z = {k: (math.atanh(b) - math.atanh(a)) / se for k, (a, b) in
         {217: (0.98, 0.96), 933: (0.92, 0.86), 11: (0.87, 0.93)}.items()}
    assert {k: round(v, 2) for k, v in z.items()} == {217: -2.45, 933: -2.06, 11: 2.27}
    assert "feature 217 ($-2.45$), 933 ($-2.06$) and 11 ($+2.27$)" in SOL


def test_the_counts_of_exercises_5_and_7_and_the_problem():
    assert round(1.96 ** 2 * 0.09 / 0.01) == 35 and round(1.96 ** 2 * 0.25 / 0.01) == 96
    assert min(n for n in range(1, 100) if wilson_upper(0, n) < 0.1) == 35
    assert round(wilson_upper(0, 35), 3) == 0.099 and round(wilson_upper(1, 60), 3) == 0.089
    assert "35 detections in 35, or 59 in 60 (Wilson upper ends 0.099 and 0.089)" in SOL
    assert 16 * 464 * 9 + 200 == 67_016 and 16 * 8 * 464 == 59_392
    assert "$16 \\times 464 \\times 9 + 200 = 67\\,016$" in SOL and "$16 \\times 8 \\times 464 = 59\\,392$" in SOL
    with open(ROOT / "figdata/alignment/16-automated-alignment-research/scores.csv", encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    low = (sum(float(r["sample"]) <= 0.9 for r in rows), sum(float(r["every"]) <= 0.9 for r in rows))
    assert low == (557, 885) and "557 of the 1\\,022 features" in SOL and "and 885 on every position" in SOL


@pytest.mark.reference
def test_which_fix():
    for line in run("which_fix.py")[1:]:
        kinds, rest = line[:24].strip(), line[24:].split()
        random = rest[0].replace(",", "\\,") if rest[0] != "2000" else "2\\,000"
        assert f"{kinds} & {random} & {rest[1]} & {rest[2]}" in SOL, line


@pytest.mark.reference
def test_lookup():  # about two minutes
    out = run("lookup.py")
    assert out[0] == "1022 features; correlation on every held-out position"
    for line in out[2:5]:
        name, median, above = line[:34].strip(), *line[34:].split()
        assert f"{name} & {median} & {above}" in SOL, line
    assert out[5] == "two-token table above the explanation on 0.81" and "on 0.81 of features" in SOL


@pytest.mark.reference
def test_patch_layers():
    for line in run("patch_layers.py")[1:]:
        cells = line.split()
        assert " & ".join(cells) in SOL, line


@pytest.mark.reference
def test_review():  # about two minutes with the audits cached
    out = run("review.py")
    for line in out[1:5]:
        name, where = line[:25].strip(), line[26:42].strip()
        rest = line[42:].split()
        cells = f"{name} & {where} & {rest[0]} of 60 & {rest[3]} {rest[4]} {rest[5]} & {rest[6]} {rest[7]} {rest[8]}"
        assert cells in SOL, line
    assert out[5] == "auditing agent: detected 4 of 10 [0.17, 0.69], false alarms 0 of 7 [0.00, 0.35]"
