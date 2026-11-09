"""Every number in chapter 24's solutions, recomputed or checked against the exercise scripts' output. All exact."""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
EXERCISES = HERE / "exercises"
SOL = " ".join((ROOT / "parts/inference/solutions/24-the-economics-of-a-token.tex").read_text(encoding="utf8").split())


def run(script):
    return subprocess.run([sys.executable, script], capture_output=True, text=True, cwd=EXERCISES, check=True,
                          timeout=600).stdout


def test_arithmetic():
    assert round(11.1915 / 0.0384) == 291 and "about 290 times cheaper" in SOL
    assert round(1 - 1.11 / 2, 2) == 0.44 and round(66.2 / 51.4, 2) == 1.29
    assert round(4 / 3600 / 5000 * 1e6, 2) == 0.22 and round(0.2222 / 0.3 / 0.5, 2) == 1.48
    assert round(2.806 / 0.073) == 38 and "a factor of almost 40" in SOL


def test_exercises():
    out = run("ex1_energy.py")
    assert "400 W at $0.10/kWh: $0.040 an hour, 1.3%" in out and "700 W at $0.20/kWh: $0.140 an hour, 3.1%" in out
    out = run("ex2_per_parameter.py")
    assert "$  11.1915 a billion" in out and "$   0.0384 a billion" in out
    out = run("ex3_kv_batch.py")
    assert "6.7B : 0.50 MiB a token, 1 GPU,  127 sequences of 1,000,  31 of 4,000" in out and "65.2B: 2.50" in out
    out = run("ex4_knee_cost.py")
    assert "utilisation  90%: wait  9.00 service times, cost x1.11" in out and "at most 80%" in out
    out = run("ex5_cache_tiers.py")
    assert "break-even  6.6 s" in out and "break-even  2.1 s" in out and "131.1 s in host" in out
    out = run("ex6_cached_blend.py")
    assert "61.5%" in out and "blended $ 3.849, with cached reads $ 2.951,  23% less" in out
    assert "blended $10.777, with cached reads $ 8.650,  20% less" in out
    out = run("ex7_margin.py")
    assert "revenue $0.83" in out and "lowest  cost $  0.51" in out and "highest cost $ 12.40" in out
    assert "cases with a loss: 32 of 36" in out
    out = run("ex8_rented_batch.py")
    assert "9.5 workers on average; interactive cost 66.2, price 132.4" in out and "0.29 per interactive" in out
    out = run("pb_cost_model.py")
    for printed in ("$0.257 a million output", "26.3 %: $0.977", "$0.266; without the cache $0.328",
                    "range $0.073 to $2.806", "context     $0.745", "utilisation $0.264", "bandwidth   $0.212"):
        assert printed in out, printed
    for written in ("25.7 cents", "97.7 cents", "26.6 cents, or 32.8", "7.3 cents to 2.81 dollars", "74.5 cents",
                    "26.4 cents", "21.2", "83 cents", "12.40 dollars", "32 of the 36", "66.2 worker-hours",
                    "132.4", "0.29 batch requests", "51.4 worker-hours", "61.5\\,\\%", "6.6\\,s on the A100",
                    "2.1\\,s on the H100", "13.1 and 4.1\\,s"):
        assert written in SOL, written
