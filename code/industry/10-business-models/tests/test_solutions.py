"""Every number in chapter 10's solutions, checked against the exercise scripts' output. All read hand-typed
tables or invented inputs with fixed seeds, so all are exact everywhere."""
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
    has(run("ex1_cache.py"), "cache hits 100%: input 0.070, blended 0.3275, 31.4% lower",
        "cache hits 100%: input 0.140, blended 0.6525, 32.0% lower", "90%: input 0.090, blended 0.3425, 28.3%",
        "90%: input 0.181, blended 0.6833, 28.8%", "50%: input 0.170, blended 0.4025, 15.7%", "blended 0.8063, 16.0%")
    has(SOL, "falls by 31.4\\,\\% and R1's by 32.0\\,\\%", "by 28.3\\,\\% and 28.8\\,\\%", "by 15.7\\,\\% and 16.0\\,\\%")
    assert round(100 * 3 * 0.27 / 1.91) == 42 and round(100 * (1 - 0.07 / 0.27)) == 74
    has(SOL, "input is 42\\,\\% of V3's", "saves 74\\,\\%")
    has(run("ex2_flash.py"), "change -23.3%", "change -13.9%", "change +10.0%", "change +30.8%", "no change at 6.67")
    has(SOL, "fell by 23.3\\,\\%, at three by 13.9\\,\\%", "rose by 10.0\\,\\% and at twenty by 30.8\\,\\%", "6.67 input")
    has(run("ex3_before_cut.py"), "between 0.3333 and 0.3488; whole cents in range: 0.34",
        "between 1.0169 and 1.0526; whole cents in range: 1.02, 1.03, 1.04, 1.05")
    has(SOL, "\\$0.3333 and \\$0.3488, so \\$0.34", "\\$1.0169 and \\$1.0526, so \\$1.02 to \\$1.05")
    has(run("ex4_fit.py"), "all six: 42.6x", "without GPT-4-0314                  75.9x",
        "without Gemini-1.5-Flash-2024-05    31.4x", "end points only: 26.5x a year, halves in 2.5 months",
        "first three points: 6.3x a year; last three: 4.1x a year", "312x in 1.75 years")
    has(SOL, "42.6 times a year", "31.4 times", "75.9 times", "26.5 times a year, a halving every 2.5 months",
        "6.3 times a year and the last three 4.1 times", "312 times over 1.75 years")
    has(run("ex5_sigma.py"), "sigma 1.0: simulated margin   67.3%, from the mean   67.0%",
        "sigma 1.4: simulated margin   47.8%, from the mean   46.7%", "sigma 1.8: simulated margin    3.6%, from the mean   -1.1%",
        "sigma 1.9: simulated margin  -14.8%, from the mean  -21.6%",
        "sigma 2.2: simulated margin -103.6%, from the mean -124.9%", "sigma = 1.794")
    has(SOL, "67.3\\,\\% against 67.0", "47.8 against 46.7", "3.6 against $-1.1$", "$-14.8$ against $-21.6$",
        "$-103.6$ against $-124.9$", "$\\sigma=1.794$")
    has(run("ex6_seats.py"), "customer pays $   37,921, serving costs $    9,307, margin  75.5%",
        "customer pays $   30,000, serving costs $    9,307, margin  69.0%",
        "heaviest user: 303M tokens, $1,840 on seat + usage, $60 flat; serving costs $607",
        "median user: 1.9M tokens, $31.57 on seat + usage")
    has(SOL, "\\$37\\,921, serving costs \\$9\\,307", "75.5\\,\\%", "\\$30\\,000 and the margin is 69.0", "303 million",
        "\\$1\\,840", "\\$607", "1.9 million tokens, pays \\$31.57")
    has(run("ex7_season.py"), "day 199: run-rate  463.9", "day 206: run-rate  444.5", "day 213: run-rate  424.8",
        "day 227: run-rate  433.5", "day 241: run-rate  490.1", "would show 472.5; measured 424.8 (-10.1%)", "= 364 days")
    has(SOL, "463.9", "444.5 and then 424.8", "10.1\\,\\% below the 472.5", "433.5", "490.1", "364 days")
    has(run("ex8_filed.py"), "+109.3%, a month +27.9%", "+75.6%, a month +20.6%", "+47.6%, a month +13.9%",
        "+131.9%, a month +32.4%", "+144.2%, a month +34.7%", "+46.7%, a month +13.6%",
        "13.6% a month: run-rate / trailing = 1.84", "about $4.7bn")
    has(SOL, "109.3, 75.6, 47.6, 131.9, 144.2 and 46.7", "27.9, 20.6, 13.9, 32.4, 34.7 and 13.6", "1.84 times",
        "stated 2.01", "47.6\\,\\% in the last quarter of 2025", "\\$4.7 billion")


def test_problem():
    out = run("pb_price_plan.py")
    has(out, "no cache: $1.800", "cache hits: $1.296", "median 3.02M, mean 12.66M, 99th percentile 149.3M",
        "at $20: 80.4%", "at $20, no cap: 18.0%", "at $40, no cap: 59.0%", "cause 27.3% of the cost",
        "$20: break-even cap 15.43M tokens, touches 16.5%, plan margin 64.5%; 99th percentile above it: True",
        "$40: break-even cap 30.86M tokens, touches 8.5%, plan margin 76.4%; 99th percentile above it: True",
        "$1.584 a million, break-even cap 12.63M", "plan margin 56.6%", "36.32M tokens (margin 50.0%), touches 7.1%")
    has(SOL, "\\textbf{1.} \\$1.800", "\\textbf{2.} \\$1.296", "3.02 million, mean 12.66 million, 99th percentile 149.3",
        "\\textbf{4.} 80.4", "\\textbf{5.} 18.0", "\\textbf{6.} 59.0", "\\textbf{7.} 27.3", "\\textbf{8.} 15.43",
        "\\textbf{9.} 16.5", "\\textbf{10.} 64.5", "30.86 million tokens, touching 8.5", "\\textbf{12.} 76.4",
        "\\$1.584 a million; the break-even cap falls to 12.63", "\\textbf{15.} 56.6", "\\textbf{16.} 36.32",
        "\\textbf{17.} 7.1")


def test_interview():
    has(SOL, "at most \\$4.8 billion of \\$18.8 billion")
