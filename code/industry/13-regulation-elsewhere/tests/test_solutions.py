"""Every number in chapter 13's solutions, checked against the exercise scripts' output. All read hand-typed
tables or chapter 4's derived Epoch AI table, so all are exact everywhere."""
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
    out = run("ex1_large.py")
    has(out, "A: $   480M  not large", "B: $   520M  large", "C: $   990M  large  (own revenue alone: not large)",
        "D: $   499M  not large", "A: $   650M  large", "B: $   410M  not large", "C: $  1070M  large",
        "D: $   501M  large")
    has(SOL, "B (\\$520M) and C (\\$990M with its affiliates, \\$90M alone)", "A (\\$480M) and D (\\$499M)",
        "A (\\$650M), C (\\$1\\,070M) and D (\\$501M)", "B (\\$410M)")
    out = run("ex2_rounding.py")
    has(out, "true in [9.550e+25, 9.650e+25)  share above the line 0.00",
        "true in [9.500e+25, 1.050e+26)  share above the line 0.50",
        "true in [1.050e+26, 1.150e+26)  share above the line 1.00",
        ">= 10^26  as stated True   low end False  high end True")
    has(SOL, "$9.55$ to $9.65\\times10^{25}$", "$1.05$ to $1.15\\times10^{26}$", "$0.95$ to $1.05\\times10^{26}$")
    has(run("ex3_finetune.py"), "1.60e+25 FLOP more (19.0% of the base),   6.67T",
        "5.00e+24 FLOP more ( 5.3% of the base),   2.08T", "1.00e+24 FLOP more ( 1.0% of the base),   0.42T")
    has(SOL, "$1.6\\times10^{25}$ FLOP, 19.0\\,\\% of the base, or 6.67T", "$5.0\\times10^{24}$, 5.3\\,\\%, 2.08T",
        "$1.0\\times10^{24}$, 1.0\\,\\%, 0.42T")
    has(run("ex4_cac.py"), "filed   748", "annual rate  47.0%", "annual rate  67.9%", "annual rate 117.1%",
        "annual rate 100.7%", "ratio 0.604", "ratio 0.657")
    has(SOL, "748 at the end of 2025", "47.0, 67.9, 117.1 and 100.7", "0.604 to 0.657")
    has(run("ex5_bio.py"), "above 10^23: 157; tagged Biology: 3; tagged Biology only: 2", "Galactica",
        "3.24e+23", "6.20e+23", "1.07e+24", "93x below 10^26")
    has(SOL, "Of the 157 models", "$3.24\\times10^{23}$", "$6.20\\times10^{23}$", "$1.07\\times10^{24}$",
        "93 times below")
    has(run("ex6_penalties.py"), "3 violations: California $    3M   New York $    7M",
        "10 violations: California $   10M   New York $   28M", "EUR 60M", "EUR 500M")
    has(SOL, "\\$1M, \\$3M and \\$10M", "\\$1M, \\$7M and \\$28M", "EUR~60M", "EUR~500M")
    out = run("ex7_asof.py")
    has(out, "2023-12-31         2                 1   0", "2024-12-31         2                 2   0",
        "2025-06-30         0                 0   0", "2025-12-31         1                18   18",
        "2026-06-30         3                21   21", "2026-12-31         3                26   26",
        "2027-06-30         4                26   26")
    has(SOL, "1 model at the end of 2023 and 2 in 2024", "18 models at the end of 2025, 21 and 26 in 2026")
    has(run("ex8_lag.py"), "18.9 months", "> 1e23: 2019-10-30", "2021-09-03", "22.1 months later",
        "2023-03-15", "18.3 months later", "2025-02-17", "23.2 months later")
    has(SOL, "18.9 months", "22.1, 18.3 and 23.2 months", "30~October 2019, 3~September 2021, 15~March 2023 and "
        "17~February 2025")


def test_problem():
    out = run("pb_one_model.py")
    has(out, "pre-training 6PD 8.100e+25; with RL and fine-tuning 1.030e+26",
        "1e+25: pre-training x8.100, cumulative x10.300", "1e+26: pre-training x0.810, cumulative x1.030",
        "1.90e+25 (cut by 3.0e+24)", "stated to two figures: 1.0e+26")
    rel = out.split("coverage on 2026-03-01")[0]
    has(rel, "California SB 53  large frontier developer", "New York RAISE    large frontier developer",
        "criterion 1 met", "no duty")
    early = out.split("coverage on 2026-03-01")[1]
    has(early, "California SB 53  frontier developer", "New York RAISE    not in effect")
    has(SOL, "$8.10\\times10^{25}$ FLOP", "$1.03\\times10^{26}$ FLOP", "8.1 times $10^{25}$ and 0.81",
        "10.3 times and 1.03 times", "By $3.0\\times10^{24}$ FLOP, to at most $1.90\\times10^{25}$",
        "\\textbf{5.} $1.0\\times10^{26}$")
    assert 1.03e26 - 4e24 < 1e26 and "fall to $9.9\\times10^{25}$" in SOL
