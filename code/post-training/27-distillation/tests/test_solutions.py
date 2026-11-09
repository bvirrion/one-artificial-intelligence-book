"""Every numerical answer in the solutions file, recomputed. Scripts that read the run cache are `reference`."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/post-training/solutions/27-distillation.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script: str) -> str:
    out = subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True, check=True)
    return out.stdout


def test_arithmetic():
    ratio = 1 + 942_848 / (3 * 171_264)
    assert round(ratio, 3) == 2.835 and "= 2.835$" in SOL and int(1500 * ratio) == 4252
    assert round(1 + 10 / 3, 2) == 4.33 and "$1 + 10/3 = 4.33$" in SOL
    assert round(3.311 - 3.162, 3) == 0.149 and round(3.249 - 3.162, 3) == 0.087
    assert round(0.087 / 0.149, 2) == 0.58 and "58\\,\\%" in SOL
    assert round((1 - 10 / 3000) ** 300, 2) == 0.37 and "\\approx 0.37$" in SOL
    assert round((29 / 30) ** 100, 3) == 0.034 and "= 0.034$" in SOL
    assert round((6 * 0.45 - 0.117) / 5, 3) == 0.517 and "= 0.517$" in SOL
    assert 1500 * 16 * 64 == 1_536_000 and round(1_536_000 * 528 * 2 / 1e9, 1) == 1.6


def test_zero_kl():
    out = run("zero_kl.py")
    assert "formula: nan" in out and "0 log 0 = 0: 0.6931" in out and "soft_kl on logits (0, -inf) and (0, 0): 0.6931" in out


@pytest.mark.reference
def test_entropy_t():
    out = run("entropy_t.py")
    assert "8.5 bits at T = 5.65" in out and "9.04 bits" in out
    assert "T=1: top 0.333, true 0.059, ratio 5.61" in out and "T=8: top 0.008, true 0.006, ratio 1.24" in out
    assert "8.5 bits at $T = 5.65$" in SOL and "1.24 at~8" in SOL


@pytest.mark.reference
def test_equal_compute():
    out = run("equal_compute.py")
    for line in ("seed 1: soft at 1500 steps 3.1589; alone first at or below it at step 2250",
                 "seed 2: soft at 1500 steps 3.1541; alone first at or below it at step 2000",
                 "k = 4: one student step costs 1.459 plain steps, 1500 steps cost 2188",
                 "k = 8: one student step costs 1.229 plain steps, 1500 steps cost 1844",
                 "seed 1 at 4252 steps, validation loss: soft 2.830, alone 2.963"):
        assert line in out
    assert "2\\,250, 2\\,000 and 2\\,250" in SOL and "2.830 on validation, against 2.963" in SOL


@pytest.mark.reference
def test_quirk_dose():
    out = run("quirk_dose.py")
    for k, rate in ((1, "0.00"), (3, "0.01"), (10, "0.80"), (30, "0.94"), (100, "0.97")):
        assert f"{k:>4} quirk prompts: quirk rate {rate}" in out
    assert "with 10, on 0.80; with 30, 0.94; with 100, 0.97" in SOL


@pytest.mark.reference
def test_quirk_strip():
    out = run("quirk_strip.py")
    assert "stripped from 101 replies: quirk 0.00" in out and out.count("quirk 0.00, echo") == 3
    assert "101 replies were stripped" in SOL


@pytest.mark.reference
def test_wide_on_policy():
    out = run("wide_on_policy.py")
    for line in ("on-policy, 32 prompts x 32, seed 1           0.448         0.428   3.004",
                 "on-policy, 32 prompts x 32, seed 2           0.450         0.421   2.994",
                 "on-policy, 32 prompts x 32, seed 3           0.445         0.421   3.002"):
        assert line in out
    assert "0.445 to 0.450" in SOL and "2.994 to 3.004" in SOL


@pytest.mark.reference
def test_budget():
    out = run("budget.py")
    for line in ("    100 queries: suite 0.120, add 0.103", "   3000 queries: suite 0.462, add 0.613",
                 "fit s(n) = 0.491 - 9.30 n^-0.70; s(10000) = 0.476", "target 0.40: 740 queries",
                 "target 0.45: 2,303 queries", "   3000 queries: suite 0.390, add 0.117, the five others 0.445",
                 "the five others: fit 0.714 - 1.15 n^-0.18", "(5 x 0.714 + 0.117) / 6 = 0.615", "target 0.45 needs the others at 0.517: 17,463 queries"):
        assert line in out
    assert "17\\,463 queries, against 2\\,303" in SOL and "$a = 0.491$, $b = 9.30$, $c = 0.70$" in SOL
