"""The numbers chapter 8's solutions quote. The folded stacks and the queue model are exact;
the sampled and profiled exercises are `reference` tests of this machine, checked by bands."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/hardware/solutions/08-profilers.tex")
               .read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(name):
    return subprocess.run([sys.executable, f"exercises/{name}.py"], cwd=HERE,
                          capture_output=True, text=True, check=True).stdout


def nums(line):
    return [float(x) for x in re.findall(r"\d+\.?\d*", line.replace(",", ""))]


def test_exact():
    ex3 = run("ex3_folded")
    assert "attention self 35.0%" in " ".join(ex3.split()) and "mlp 37.5\\,\\%" in SOL
    ex6 = run("ex6_regimes").splitlines()
    assert "device busy 98%" in " ".join(ex6[2].split()) and "20, 40 and 98\\,\\%" in SOL
    assert "4005 us" in ex6[6] and "4,005 microseconds" in SOL
    ex7 = run("ex7_graph")
    assert "step 90 us" in " ".join(ex7.split()) and "from 202 to 90 microseconds" in SOL
    assert round(100_001 * 69e-9 * 1e3, 1) == 6.9 and "\\approx 6.9$ ms" in SOL
    assert [round(k * 0.7 % 1, 1) for k in range(10)] == \
        [0.0, 0.7, 0.4, 0.1, 0.8, 0.5, 0.2, 0.9, 0.6, 0.3]


@pytest.mark.reference
def test_measured():
    """Times and samples on this laptop: only bands and orderings."""
    shares = [nums(line) for line in run("ex1_calls").splitlines()]
    assert all(row[-1] > 2 * row[-2] * 0.9 for row in shares[:2]) and shares[2][-1] > 55
    widths = [nums(line) for line in run("ex2_samples").splitlines()]
    assert widths[0][1] < widths[1][1] < widths[2][1] and all(0.5 < w[-1] < 0.8 for w in widths)
    sig = {line.split()[0]: nums(line) for line in run("ex4_signal_sampler").splitlines()[1:]}
    assert sig["step"][-1] > 75 and sig["step"][0] < 50
    gaps = [nums(line)[-1] for line in run("ex5_gaps").splitlines()]
    assert gaps[0] > gaps[1] > gaps[2]
    alias = {nums(line)[0]: nums(line)[1] for line in run("ex8_alias_periods").splitlines()}
    assert alias[1.0] > 80 and alias[2.0] > 80 and 35 < alias[0.5] < 65 and 20 < alias[0.7] < 40


@pytest.mark.reference
def test_problem():
    lines = run("pb_which_profiler").splitlines()
    truth, sampled, raw, fixed = (nums(line) for line in lines)
    assert sampled[1] - 1 <= truth[0] <= sampled[2] + 1
    # the corrected share may land a little either side of the truth on a busy machine
    assert raw[0] > 2 * truth[0] and abs(fixed[0] - truth[0]) < (raw[0] - truth[0]) / 2
