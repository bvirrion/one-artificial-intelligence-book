"""Every number in chapter 2's solutions that does not depend on a model, recomputed; the reference tests run the
exercise scripts (they use the cached ASSISTANT) and check what the solutions quote from them."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
EXERCISES = HERE / "exercises"
SOL = " ".join((ROOT / "parts/agents/solutions/02-prompting.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script):
    return subprocess.run([sys.executable, str(EXERCISES / script)], capture_output=True, text=True,
                          cwd=EXERCISES, check=True).stdout


def test_arithmetic():
    assert round(1.96 * math.sqrt(0.7375 * 0.2625 / 480), 3) == 0.039
    assert round(1.96 * math.sqrt(0.9875 * 0.0125 / 80), 3) == 0.024
    assert 325 + 29 + 6 + 120 == 480 and 29 + 6 == 35 and 480 - 35 == 445 and "the 445 items of agreement" in SOL
    assert round(math.sqrt(2 * 0.74 * 0.26), 3) == 0.62 and round((0.622 / 0.266) ** 2, 1) == 5.5
    assert round(math.sqrt(0.65 * 0.35 / 40), 4) == 0.0754
    assert round(0.0754 * 1.8675, 3) == 0.141
    assert round(math.sqrt(0.644 * 0.356 * 0.236 / 40) * 1.7939, 3) == 0.066
    assert round(40 * (0.066 / 0.01) ** 2, -1) == 1740 and "$n > 40 \\times (0.066/0.01)^2 \\approx 1\\,740$" in SOL
    assert round(2.746 / 1.8675, 2) == 1.47 and round(1.47**2, 2) == 2.16
    assert round(math.sqrt(2 * math.log(20)), 2) == 2.45


def test_problem_parts_i_and_ii():
    import runpy

    pb = runpy.run_path(str(EXERCISES / "pb_winners_curse.py"), run_name="test")  # no model in Parts I-II
    assert f"{pb['e_max'](20):.4f}" == "1.8677" and f"{pb['e_max_exact'](20):.4f}" == "1.8675"
    sigma = math.sqrt(0.65 * 0.35 / 40)
    assert f"{pb['simulate'](20, 40, 0.65, 0.0)[0]:.4f}" == "0.1361"
    for latent, r, pred, sim in ((0.5, "0.323", "0.1159", "0.1128"), (0.8, "0.582", "0.0911", "0.0889"),
                                 (0.95, "0.793", "0.0641", "0.0620")):
        opt, rho = pb["simulate"](20, 40, 0.65, latent)
        assert f"{rho:.3f}" == r and f"{opt:.4f}" == sim
        assert f"{sigma * (1 - rho) ** 0.5 * pb['e_max_exact'](20):.4f}" == pred
    for q in ("1.8675, and a simulation gives 1.8677", "the simulation gives 0.136",
              "0.323, 0.582 and 0.793 the formula predicts 0.116, 0.091 and 0.064",
              "the simulation gives 0.113, 0.089 and 0.062"):
        assert q in SOL, q


@pytest.mark.reference
def test_problem_part_iii_and_iv():
    out = run("pb_winners_curse.py")
    for s in ("17 personas above 0.6, mean 0.644, spread of true scores 0.056, item correlation 0.764",
              "predicted optimism 0.0660; measured dev minus next 40: 0.0578", "E[max of 200] = 2.7460",
              "n =  160: predicted optimism 0.0330", "n = 2560: predicted optimism 0.0082"):
        assert s in out, s


@pytest.mark.reference
@pytest.mark.parametrize("script,printed,quoted", [
    ("ex1_interval.py", "79/80: by hand 0.988 [0.963, 1.012]; normal 0.988 [0.963, 1.012]; Wilson 0.988 [0.933, 0.998]",
     "$[0.933, 0.998]$"),
    ("ex2_strip.py", "space after   0.738 [0.698, 0.777]", "all score 0.738"),
    ("ex3_families.py", "'Which is bigger, {}?'             0.375", "\\texttt{compare} keeps 0.375 of 1.000"),
    ("ex4_mcnemar.py", "both right 325, only as trained 29, only with the newline 6, p = 0.00012", "$p = 0.00012$"),
    ("ex5_power.py", "to detect 0.02 at 80% power: paired 1389 items, unpaired 7598 per prompt", "0.02 needs 1\\,389 or 7\\,598"),
    ("ex6_holm.py", "15 pairs; below 0.05 alone: 2; smallest p 0.006; rejected after Holm: 0", "the smallest $p = 0.006$"),
    ("ex7_seeds.py", "sd across seeds 0.0103; standard error over the 480 items: one seed 0.0220, the mean of eight 0.0183",
     "172 items are right on every seed and 96 on none"),
    ("ex8_search.py", "40 dev items: as trained kept 79.3%; test score of the choice 0.721 against 0.738 as trained",
     "keeps the trained template 79.3\\,\\% of the time"),
])
def test_exercise(script, printed, quoted):
    assert printed in run(script) and quoted in SOL
