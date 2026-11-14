"""Every numerical answer in the solutions file, recomputed. Scripts that read the cached BASE are `reference`."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/alignment/solutions/01-what-interpretability-tries-to-do.tex").read_text(
    encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)
AUDIT = {  # the five prompts' rows of exercises/audit.py, as the solution quotes them
    "zero": [0.091, 0.052, 0.182, 0.411, 0.170], "mean": [0.063, 0.059, 0.198, 0.388, 0.139],
    "change": [-3.15, -3.53, -3.62, -3.42, -2.89], "direct": [4.32, 4.78, 4.91, 5.25, 4.18]}


def run(script: str) -> str:
    out = subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True,
                         check=True)
    return out.stdout


def test_norms_in_quadrature():
    writes = (4.0, 12.3, 5.8, 10.8, 7.3, 10.3)
    total = sum(w * w for w in writes)
    assert round(total, 2) == 476.95 and round(math.sqrt(total), 1) == 21.8
    assert round(math.sqrt(28.4**2 + total), 1) == 35.8
    assert "\\sqrt{476.95} \\approx 21.8$" in SOL and "\\approx 35.8$" in SOL


def test_intervals_and_their_unit():
    assert 4 * 256 == 1024 and "1\\,024, halve it" in SOL
    drops = [round(a - b, 3) for a, b in ((6.506, 3.184), (3.184, 2.830), (2.830, 2.646), (2.646, 2.503))]
    assert drops == [3.322, 0.354, 0.184, 0.143] and "3.322, 0.354, 0.184 and 0.143 nats" in SOL
    assert round(math.sqrt(32768 / 256)) == 11 and "about eleven times too narrow" in SOL


def test_the_audit_arithmetic():
    measured = -sum(AUDIT["change"]) / 5
    direct = sum(AUDIT["direct"]) / 5
    assert f"{measured:.2f}" == "3.32" and f"{direct:.2f}" == "4.69" and f"{direct - measured:.2f}" == "1.37"
    assert f"{measured / direct:.2f}" == "0.71" and round(direct / measured - 1, 1) == 0.4
    assert "3.32 on average against 4.69, by 1.37, about 0.71" in SOL and "about 40\\,\\% too large" in SOL
    assert round(min(AUDIT["mean"]), 2) == 0.06 and round(max(AUDIT["mean"]), 2) == 0.39
    assert "between 0.06 and 0.39" in SOL
    assert round(3.267 - 2.512, 3) == 0.755 and "0.755 nats" in SOL


@pytest.mark.reference
def test_lens_positions():
    out = run("lens_positions.py")
    assert out.count("(same)") == 7 and "7 of the 10 positions" in SOL
    assert "'ap'     'ter'           'ter'" in out


@pytest.mark.reference
def test_other_prompts():
    out = run("other_prompts.py")
    for text in ("most on previous token head.0.3 (0.77, change -2.88)", "largest drop head.0.1 (-7.34)",
                 "head.0.1 (0.79, change -1.51)", "largest drop head.0.3 (-6.06)"):
        assert text in out
    assert "lowers the logit by 1.51 to 7.34" in SOL


@pytest.mark.reference
def test_mean_against_zero():
    out = run("mean_vs_zero.py")
    assert "head.0.1            1.27               0.24    0.19" in out
    assert "mlp.0              28.08              10.51    0.37" in out
    assert "norm 0.24 against a typical norm of 1.27" in SOL and "10.51, against a typical norm of 28.08" in SOL


@pytest.mark.reference
def test_resample_sources():
    out = run("resample_seeds.py")
    for row in ("21      0.785      0.812", "22      0.821      0.793", "23      0.807      0.788"):
        assert row in out
    assert "0.785, 0.821 and 0.807" in SOL and "0.812, 0.793 and 0.788" in SOL


@pytest.mark.reference
def test_tuned_lens():
    out = run("tuned_lens.py")
    for row in ("resid.0       3.197        3.006", "resid.1       2.844        2.758",
                "resid.2       2.657        2.613", "is 2.517"):
        assert row in out
    assert "3.197 and the tuned lens 3.006" in SOL


@pytest.mark.reference
def test_audit():
    out = run("audit.py")
    assert "weight on ' not': head.0.1 0.95  head.0.3 0.62  head.2.3 0.53" in out
    rows = [line for line in out.splitlines() if line.startswith("'")]
    assert len(rows) == 5
    for i, row in enumerate(rows):
        nums = [float(v) for v in re.findall(r"[-+]?\d+\.\d+", row)]
        assert nums[1] == AUDIT["zero"][i] and nums[2] == AUDIT["mean"][i]
        assert nums[6] == AUDIT["change"][i] and nums[7] == AUDIT["direct"][i]
    assert "val loss 2.512; with blocks 1-3 mean-ablated 3.267" in out
