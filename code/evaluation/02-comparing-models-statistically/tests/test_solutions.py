"""Every numerical answer in the solutions file, recomputed. Scripts that load the cached assistants are `reference`."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest
from lab.quality import wilson
from scipy.stats import binom, norm

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/evaluation/solutions/02-comparing-models-statistically.tex").read_text(encoding="utf8")
               .split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)
Z = norm.ppf(0.975) + norm.ppf(0.8)


def run(script: str) -> str:
    out = subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True, text=True, check=True)
    return " ".join(out.stdout.split())


def test_arithmetic():
    q, mu = 178 / 1200, 42 / 1200
    sd = math.sqrt(q - mu ** 2)
    assert round(sd, 4) == 0.3835 and round(sd * math.sqrt(1200 / 1199), 4) == 0.3837
    assert round(sd * math.sqrt(1200 / 1199) / math.sqrt(1200), 4) == 0.0111
    assert round(42 / math.sqrt(178), 3) == 3.148 and round(42 / math.sqrt(178 - 42 ** 2 / 1200), 3) == 3.161
    lo, hi = wilson(197, 200)
    assert (round(lo, 3), round(hi, 3)) == (0.957, 0.995) and round(wilson(200, 200)[0], 3) == 0.981
    assert round(0.1385 + 0.1313 - 2 * 0.0626, 4) == 0.1446 and round(1 / (1 - 0.464), 2) == 1.87
    assert round(math.sqrt((0.1061 + 0.0697) / 1200), 4) == 0.0121 and round(math.sqrt(2 * 0.0697 / 1200), 3) == 0.011
    assert round(Z ** 2 * 0.1471 / 1e-4) == 11546 and round(Z ** 2 / 9 / 0.0009) == 969
    assert round(Z * 0.38 / math.sqrt(1200), 3) == 0.031 and round(Z * 0.0995 / 0.01) ** 2 in range(770, 790)
    assert round(1 - 0.95 ** 5, 3) == 0.226 and round(1 - 0.95 ** 20, 3) == 0.642
    z20 = norm.ppf(1 - 0.05 / 40)
    assert round(z20, 3) == 3.023 and round((z20 + norm.ppf(0.8)) * sd / math.sqrt(2000), 3) == 0.033
    assert round(21975 / 11547, 2) == 1.90 and round(27485 / 21975, 2) == 1.25
    assert round(norm.ppf(1 - 0.025 / 100), 2) == 3.48


def test_interview_numbers():
    assert round(20 / math.sqrt(60), 2) == 2.58 and round(2 * binom.sf(39, 60, 0.5), 3) == 0.013
    assert round(Z * 0.38 / math.sqrt(500), 3) == 0.048


@pytest.mark.reference
def test_exercise_scripts():
    out = run("correlation.py")
    assert "var A 0.1385 var B 0.1313 cov 0.0626 correlation 0.464" in out and "ratio 1.866" in out
    out = run("stopping.py")
    assert "40 looks stop at p < 0.05: 0.304 at p < 0.05/looks: 0.009" in out
    assert "20 looks stop at p < 0.05: 0.248 at p < 0.05/looks: 0.021" in out
    out = run("resamples.py")
    assert "from the draw of tasks 0.1061, from sampling 0.0697" in out and "K 16 score 0.773 se 0.0096" in out
    out = run("few_clusters.py")
    assert "5 wordings covers with 1.96: 0.842 with t(4) 2.78: 0.909" in out
    out = run("fdr.py")
    assert "BH true finds 2.69 of 5 false finds 0.16 any false 0.138 false share 0.038" in out
    out = run("claim_cost.py")
    assert "items for a 1-point claim at 80 % power 21,975" in out and "3 points): 969 items" in out
