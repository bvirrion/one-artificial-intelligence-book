"""Every numerical answer in the solutions file, recomputed. Scripts that read cached weights are `reference`."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/alignment/solutions/02-probes.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)
TEX = " ".join((ROOT / "parts/alignment/02-probes.tex").read_text(encoding="utf8").split())
LEDGER = {  # exercises/ledger.py, as the solution's table quotes it
    "domain": (0.513, 0.388, -0.140, 0.019, 0.016, 0.050, 0.045),
    "in formula": (0.995, 0.764, 0.227, 0.138, 0.009, 0.005, 0.009),
    "next is a digit": (0.919, 0.710, 0.151, 0.368, 0.001, -0.007, 0.009),
    "word start": (0.963, 0.758, 0.195, 0.028, 0.005, 0.011, 0.008),
}


def run(script: str) -> str:
    out = subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True,
                         check=True)
    return out.stdout


def test_precision_and_balanced_accuracy():
    found, flagged = round(0.544 * 136), round(0.006 * 5496)
    assert (found, flagged) == (74, 33) and round(found / (found + flagged), 2) == 0.69
    assert 0.0055 * 5496 > 30 and 0.0065 * 5496 < 36 and "anywhere from 30 to 35" in SOL
    assert round((0.544 + 0.994) / 2, 3) == 0.769 and "$(0.544 + 0.994)/2 = 0.769$" in SOL


def test_the_ledger_arithmetic():
    gains = {p: round(v[0] - v[1], 3) for p, v in LEDGER.items()}
    assert gains == {"domain": 0.125, "in formula": 0.231, "next is a digit": 0.209, "word start": 0.205}
    beyond = {p: round(v[3] - v[5], 3) for p, v in LEDGER.items() if p != "domain"}
    assert beyond == {"in formula": 0.133, "next is a digit": 0.375, "word start": 0.017}
    assert round(0.513 - 0.364, 3) == 0.149 and "the probe is 0.149 above it" in SOL
    by_selectivity = sorted(LEDGER, key=lambda p: -LEDGER[p][2])
    by_use = sorted(LEDGER, key=lambda p: -(LEDGER[p][3] - LEDGER[p][5]) if p != "domain" else 1)
    assert by_selectivity == ["in formula", "word start", "next is a digit", "domain"]
    assert by_use == ["next is a digit", "in formula", "word start", "domain"]
    gap = {p: by_selectivity.index(p) - by_use.index(p) for p in LEDGER}
    assert gap == {"in formula": -1, "word start": -1, "next is a digit": 2, "domain": 0}
    by_accuracy = sorted(LEDGER, key=lambda p: -LEDGER[p][0])
    d = [by_accuracy.index(p) - by_use.index(p) for p in LEDGER]
    rho = 1 - 6 * sum(x * x for x in d) / (4 * 15)
    assert sum(x * x for x in d) == 6 and round(rho, 1) == 0.4 and "= 0.4$" in SOL
    assert round(1 / 24, 2) == 0.04


def test_the_ratios_quoted_against_the_random_control():
    assert round(0.138 / 0.009) == 15 and round(0.322 / 0.039) == 8 and "fifteen and eight times" in SOL
    assert round(0.046 / 0.030, 1) == 1.5 and round(0.030 / 0.006) == 5
    assert round(0.72 * 1.5, 2) == 1.08


@pytest.mark.reference
def test_ledger():
    out = run("ledger.py")
    for prop, v in LEDGER.items():
        row = next(line for line in out.splitlines() if line.startswith(prop))
        nums = [float(x) for x in re.findall(r"[-+]?\d+\.\d+", row)]
        assert nums[0:3] == list(v[0:3]) and nums[4:] == list(v[3:]), prop


@pytest.mark.reference
def test_digit_tokens():
    out = run("digit_tokens.py")
    for row in ("'^'                           20     35   0.57", "'0'                           39     94   0.41"):
        assert row in out


@pytest.mark.reference
def test_positions():
    out = run("positions.py")
    assert [float(line.split()[-1]) for line in out.splitlines()[1:]] == [0.381, 0.417, 0.457, 0.495, 0.548]


@pytest.mark.reference
def test_split_seeds():
    out = run("split_seeds.py")
    assert "document split: mean 0.558, standard deviation 0.030" in out
    assert "token    split: mean 0.604, standard deviation 0.006" in out
    assert "0.564, 0.534, 0.520, 0.581 and 0.589" in SOL


@pytest.mark.reference
def test_mean_diff():
    out = run("mean_diff.py")
    assert "probe 0.995  difference of means 0.938" in out
    assert "new wordings:  probe 0.902  difference of means 0.755" in out
    assert "far wordings:  probe 0.913  difference of means 0.908" in out


@pytest.mark.reference
def test_random_directions():
    rows = [line.split() for line in run("random_directions.py").splitlines()[1:]]
    inside = {(int(r[0]), int(r[1])): float(r[2]) for r in rows}
    assert [inside[1, s] for s in (1, 2, 3)] == [0.004, 0.009, 0.002]
    assert [inside[8, s] for s in (1, 2, 3)] == [0.036, 0.028, 0.039]
    assert "0.004, 0.009 and 0.002 nats inside" in SOL and "0.036, 0.028 and 0.039 inside" in SOL
    assert "one random direction adds 0.002 to 0.009 nats inside formulas, eight add 0.028 to 0.039" in TEX


@pytest.mark.reference
def test_steer_controls():
    out = run("steer_controls.py")
    opens = {}
    for line in out.splitlines()[1:]:
        *name, k, o, _ = line.split()
        opens.setdefault(" ".join(name), []).append(float(o))
    assert opens == {"difference of means": [0.51, 0.89, 0.90], "probe direction": [0.41, 0.60, 0.86],
                     "random direction": [0.0, 0.0, 0.0]}
