"""Every number in chapter 9's solutions, checked against the exercise scripts' output. All read hand-typed
tables or invented inputs, so all are exact everywhere."""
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
    has(run("ex1_minimum.py"), "$67.7M to $101.5M", "growth $99.5M", "2024 $114.7M")
    has(SOL, "\\$67.7M to \\$101.5M a year", "grew by \\$99.5M, from \\$15.2M to \\$114.7M")
    has(run("ex2_growth.py"), "(+8%, +653%)", "(+256%, +28%)", "(+74%)", "share of 2023 growth: 85.9%")
    has(SOL, "653\\,\\%", "8\\,\\% in 2023", "256\\,\\% in 2023 and 28\\,\\%", "74\\,\\%", "85.9\\,\\%")
    has(run("ex3_counts.py"), "'OpenAI': 4", "'Google': 1", "{True: 3, False: 5}", "{'filing': 1, 'party statement': 7}")
    has(run("ex4_grid.py"), "      1            0.84           2.53           4.22",
        "      2            1.69           5.06           8.43", "      4            3.37          10.12          16.87")
    has(SOL, "\\$2.53, \\$5.06 and \\$10.12", "\\$1.69, \\$5.06 and \\$8.43")
    has(run("ex5_correlated.py"), "c = 0.0: k=1 0.750, k=3 0.844, k=7 0.929, k=21 0.994",
        "c = 0.1: k=1 0.750, k=3 0.834, k=7 0.911, k=21 0.969; ceiling 0.975",
        "c = 0.3: k=1 0.750, k=3 0.816, k=7 0.876, k=21 0.921; ceiling 0.925")
    has(SOL, "seven reach 0.929 and twenty-one 0.994", "0.911 and 0.969 under a ceiling of 0.975",
        "0.876 and 0.921 under 0.925")
    has(run("ex6_experts.py"), "$90/h: $569,250, $11.38 an item", "$20/h: $126,500, $2.53", "$60/h: $379,500, $7.59")
    has(SOL, "\\$569\\,250, or \\$11.38 an item")
    has(run("ex7_llama.py"), "2 min, $20/h: 51,997 rater-hours, $1.20M", "2 min, $60/h: 51,997 rater-hours, $3.59M",
        "5 min, $20/h: 129,992 rater-hours, $2.99M", "5 min, $60/h: 129,992 rater-hours, $8.97M")
    has(SOL, "51\\,997 rater-hours and cost \\$1.20M to \\$3.59M", "129\\,992 hours and cost \\$2.99M to \\$8.97M")
    has(run("ex8_agreement.py"), "p = 0.836; majority of 3 right 0.928, of 5 0.966",
        "p = 0.869; majority of 3 right 0.953, of 5 0.982")
    has(SOL, "$p = 0.836$", "0.869", "0.928 and 0.953", "0.966 and 0.982")


def test_problem():
    has(run("pb_buy_label_synth.py"), "in house: $5.06 a pair, right 0.896, $5.65 a usable pair, $1,012,000 in all",
        "vendor at $2.50: $510,120 with audit; $2.77 a usable pair", "vendor at $6.00: $1,210,120 with audit; $6.58",
        "synthetic: $12,120 with audit; $0.087 a usable pair; audit is 83% of it",
        "synthetic at 50% usable: $0.121 a usable pair, 100,000 usable pairs",
        "synthetic at 90% usable: $0.067 a usable pair, 180,000 usable pairs",
        "at 70%: 285,714; cost $12,977", "audit of 2,000 pairs in house: $10,120", "in house: $5.14", "within +/- 2.0%", "spot check: $1.69 a pair")
    has(SOL, "\\textbf{1.} \\$5.06 a pair; right 0.896", "\\textbf{2.} \\$5.65", "\\textbf{3.} \\$1\\,012\\,000",
        "\\textbf{4.} \\$10\\,120", "\\textbf{5.} \\$1.69", "\\$510\\,120 at \\$2.50 and \\$1\\,210\\,120",
        "\\textbf{7.} \\$2.77 and \\$6.58", "\\textbf{8.} \\$5.14", "\\$12\\,120 with the audit; \\$0.087",
        "\\textbf{12.} 83", "\\$0.121 a usable pair at 50", "\\$0.067 at 90", "285\\,714 pairs, \\$12\\,977", "2.0 percentage")
