"""Every number in chapter 4's solutions, checked against the exercise scripts' output. All read hand-typed tables
or the derived Epoch AI table, so all are exact everywhere."""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
EXERCISES = HERE / "exercises"
SOL = " ".join((ROOT / f"parts/industry/solutions/{HERE.name}.tex").read_text(encoding="utf8").split())


def run(script):
    return subprocess.run([sys.executable, script], capture_output=True, text=True, cwd=EXERCISES, check=True,
                          timeout=600).stdout


def has(out, *strings):
    for s in strings:
        assert s in out, s


def test_exercises():
    has(run("ex1_eras.py"), "2010-2015: 53 models, doubles every 7.1 months", "2016-2026: 428 models, doubles every 5.0")
    has(SOL, "53 models, compute doubles every 7.1 months; on 2016--2026, 428 models, every 5.0")
    has(run("ex2_confidence.py"), "{'Confident': 6, 'Likely': 1, 'Speculative': 2}", "2024: 3.8e+25 FLOP  Confident")
    has(SOL, "6 are Confident, 1 Likely and 2 Speculative")
    has(run("ex3_gopher.py"), "6PD 5.04e+23", "ratios to 6PD: 1.252 and 1.143")
    has(SOL, "$5.04\\times10^{23}$ from $6PD$; the two statements are 1.252 and 1.143 times the rule")
    has(run("ex4_bootstrap.py"), "481:  5.7 months, 95% 5.4 to 6.1", "72:  5.4 months, 95% 5.3 to 5.6",
        "51:  5.4 months, 95% 5.0 to 5.7")
    has(SOL, "72 frontier models 5.4 (5.3 to 5.6), and the 51 largest of each year 5.4 (5.0 to 5.7)")
    has(run("ex5_per_gpu.py"), "149 TFLOP/s per GPU", "327 TFLOP/s per GPU", "would have seen 37T tokens",
        "would have seen 82T tokens", "alone (Table 1): 343 TFLOP/s")
    has(SOL, "149 TFLOP/s per A100-80GB and DeepSeek-V3 327 per H800", "the figure is 343", "implies 37T tokens and 330 implies 82T")
    has(run("ex6_leave_out.py"), "5.89 months (+0.19)", "5.84 months (+0.14)", "5.83 months (+0.13)", "5.59 months (-0.11)")
    has(SOL, "to 5.89 months (+0.19)", "5.84 (+0.14)", "5.83 (+0.13)", "5.59 (-0.11)")
    has(run("ex7_spending.py"), "spending every 6.4 months", "compute x4.3, FLOP per dollar x1.17, spending x3.7")
    has(SOL, "doubling every 6.4 months", "compute $\\times4.3$, FLOP per dollar $\\times1.17$, spending $\\times3.7$")
    has(run("ex8_cost.py"), "178 models with a cost estimate; cost doubles every 10.1 months", "Epoch $5.39M",
        "Grok 4 2025-07 $388M (Speculative)")
    has(SOL, "178 of our rows", "every 10.1 months", "\\$388M", "\\$5.39M")


def test_problem():
    out = run("pb_1e26.py")
    has(out, "51 models; doubling 5.4 months; trend reaches 1e26 at 2024.96 (95% 2024.47 to 2025.47)",
        "reaches 1e27 at 2026.44", "2025-02-17 Grok 3 3.5e+26 (Likely)", "frontier trend reaches 1e26 at 2025.05",
        "all      trend reaches 1e26 at 2028.61", "51 models, 5.3 months, 1e26 at 2025.07", "408,711 cards",
        "$0.82B", "245,227 cards", "$0.49B", "compute x4.73, FLOP per dollar x1.17, price of the largest run x4.03",
        "= 18.1", "6.31/5.04 = 1.25", "6.31/5.76 = 1.10")
    has(SOL, "reaches $10^{26}$ at 2024.96", "From 2024.47 to 2025.47", "At 2026.44", "frontier models: 2025.05",
        "All 481 rows: 2028.61", "every 5.3 months and reach $10^{26}$ at 2025.07", "408\\,711 cards, \\$0.82B",
        "245\\,227 cards, \\$0.49B", "$\\times4.73$", "$\\times4.03$", "By 18.1", "factor of 1.10")
    assert round(2024.96 + 5.4 / 12, 2) == 2025.41 and "about 2025.41" in SOL
    assert round(5.76 / 5.04, 2) == 1.14 and "1.14 times" in SOL
