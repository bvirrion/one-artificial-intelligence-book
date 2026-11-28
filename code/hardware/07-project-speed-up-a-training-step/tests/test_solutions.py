"""The numbers chapter 7's solutions quote. Those computed from the captured outputs, and the
causality check, are exact; the margin run is a `reference` test of this machine; the timing
exercises are checked by ratios and orderings only."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/hardware/solutions/07-project-speed-up-a-training-step.tex")
               .read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(name):
    return subprocess.run([sys.executable, f"exercises/{name}.py"], cwd=HERE,
                          capture_output=True, text=True, check=True).stdout


def flat(name):
    return " ".join(run(name).split())


def nums(line):
    found = re.findall(r"\d[\d,]*\.?\d*(?:e[+-]?\d+)?", line)
    return [float(x.rstrip(",").replace(",", "")) for x in found]


def test_from_captured_outputs():
    ex3 = flat("ex3_break_even")
    assert "eager 3.0 s, compiled 16.4 s" in ex3
    assert "takes 3.0 s eager and 16.4 s compiled" in SOL
    assert "compiled 1441.6 s (median)" in ex3 and "1,441.6 s against 1,500.0 s" in SOL
    for pct, steps in (("1%", "90,667"), ("3%", "30,222"), ("10%", "9,067"), ("30%", "3,022")):
        assert f"{pct} a step pays for the compile after {steps} steps" in ex3
        assert steps in SOL
    pb = flat("pb_speed_report")
    assert "SDPA attention speedup 1.067 [1.053, 1.101]" in pb
    assert "SDPA + fused AdamW speedup 1.136 [1.104, 1.152]" in pb
    assert "1.136 $[1.104, 1.152]$" in SOL and "1.156 $[1.139, 1.186]$" in SOL
    assert "11,624 at best, 18,889 at the median, 69,744 at worst" in pb and "69,744" in SOL


def test_causality():
    ex2 = run("ex2_causality")
    assert "1.29e-01: READS THE FUTURE" in ex2 and "up to 0.129" in SOL


def test_problem_arithmetic():
    assert round(0.937 * 0.950, 3) == 0.890 and "\\approx 0.890" in SOL
    assert round(18889 * 15 / 14, -2) == 20200 and "about 20,200 steps" in SOL
    assert round(13.6 / (1000 * 0.015), 2) == 0.91 and "\\approx 91\\,\\%" in SOL
    assert round((7.9 - 0.47) / 0.53) == 14 and round(0.47 + 0.53 * 53) == 29


@pytest.mark.reference
def test_margin_run():
    ex8 = run("ex8_margin")
    assert "largest |difference| 9.5e-07, first nonzero at step 8, at step 200 0.0e+00" in ex8
    assert "first at step 8" in SOL


@pytest.mark.reference
def test_measured_exercises():
    """Times on this laptop: only ratios and orderings, which survive a busy machine."""
    widths = [nums(line)[-1] for line in run("ex1_rounds").splitlines()]
    assert widths[0] > widths[2] and all(0 < w < 0.6 for w in widths)   # 5 rounds: wide under load
    rows = run("ex4_batch").splitlines()
    per_token = [nums(line)[2] for line in rows[:5]]
    assert per_token[0] > per_token[-1] and 0 < nums(rows[5])[0] < 6   # the intercept is noisy
    for line in run("ex5_fused_rounds").splitlines()[1:]:
        r, lo, hi = nums(line)[1:4]
        assert 0.85 < lo <= r <= hi < 1.05
    prof = run("ex6_profile_sdpa").splitlines()
    totals = [nums(line)[:2] for line in prof if "all operators" in line]
    assert totals[1][1] < totals[0][1]            # the watched operators: steady across runs
    assert totals[1][0] < 1.1 * totals[0][0]      # the totals vary by several ms between runs
    assert "_scaled_dot_product_flash_attention_for_cpu" in " ".join(prof)
    t = {line[:17].strip(): nums(line)[-1] for line in run("ex7_bf16_matmul").splitlines()}
    assert t["bfloat16 product"] > 10 * t["float32 product"] > 10 * t["cast to bfloat16"]
