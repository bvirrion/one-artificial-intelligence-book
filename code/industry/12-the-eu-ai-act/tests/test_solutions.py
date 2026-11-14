"""Every number in chapter 12's solutions, checked against the exercise scripts' output. All read hand-typed
tables, so all are exact everywhere."""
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
    has(run("ex1_inforce.py"), "2025-02-01; stated 2025-02-02; -1 day", "2027-08-01; stated 2027-08-02; -1 day")
    has(SOL, "1~February 2025, 1~August 2025, 1~August 2026 and 1~August 2027")
    has(run("ex2_margin.py"), "GPT-3           x  31.85   +4.99 doublings   +28.5 months", "+3.99 doublings",
        "+4.12 doublings", "+1.97 doublings   +11.2 months", "-1.93 doublings")
    has(SOL, "31.85 times", "4.99 doublings or 28.5 months", "Gopher 3.99", "Chinchilla 4.12", "PaLM 1.97 or 11.2",
        "1.93 doublings above")
    has(run("ex3_modifier.py"), "1.27e+25 FLOP =   5.2126T", "3.33e+24 FLOP =   1.3717T", "3.33e+22 FLOP =   0.0137T")
    has(SOL, "$1.27\\times10^{25}$, at 5.2126T", "1.3717T tokens", "0.0137T")
    out = run("ex4_margin30.py")
    has(out, "9.93e+24  10^25 within 30%: yes  U at 10^25: 0.503", "U at 10^25: 1.007", "U at 10^25: 1.337",
        "U at 10^25: 9.057", "U at 10^25: 0.091", "U at 10^25: 0.668")
    assert out.count("within 30%: yes") == 1
    has(SOL, "$9.93\\times10^{24}$", "0.503", "1.007 or 1.337", "9.057", "0.091", "0.668")
    has(run("ex5_fines.py"), "above EUR 500M", "0.1bn: ceiling EUR       35M", "1.0bn: ceiling EUR       70M",
        "10.0bn: ceiling EUR      700M", "100.0bn: ceiling EUR    7,000M", "1.0bn: ceiling EUR       30M",
        "10.0bn: ceiling EUR      300M", "100.0bn: ceiling EUR    3,000M")
    has(SOL, "EUR~500 million", "35 and 15 million", "70 and 30", "700 and 300", "7\\,000 and 3\\,000 million")
    has(run("ex6_notify.py"), "6.15e+25 FLOP, 6.2x", "day 14.6 of 90", "day 16.3", "day 19.5")
    has(SOL, "$6.15\\times10^{25}$ FLOP, 6.2 times", "day 14.6 of 90", "day 16.3 or 19.5")
    has(run("ex7_moe.py"), "18.1x more", "22.9x more", "2.48T", "14.27T", "45.05T", "326.80T", "implied: 3.00",
        "implied: 0.17")
    has(SOL, "18.1 times", "22.9 times", "2.48T", "14.27T", "45.05T and 326.80T", "utilisation of 3.00", "implies 0.17")
    has(run("ex8_epoch.py"), "2019      38      1      0", "2020      33      2      0", "2021      62      8      0",
        "2022      60     21      0", "2023      65     27      4", "2024      46     39      6",
        "2025      41     37      8", "2026      23     22      8", "all      481    157     26")
    has(SOL, "481 models; 157", "26 above", "1 in 2019, 2 in 2020, 8 in 2021, 21 in 2022, 27 in 2023, 39 in 2024 and 37",
        "4, 6, 8 and 8", "37 of the table's 41")


def test_problem():
    has(run("pb_model_and_act.py"), "6PD 6.30e+24; hardware at 38% 6.65e+24, at 50% 8.75e+24",
        "fine-tuning: 4.20e+23; synthetic data generation: 2.00e+24", "6.72e+24 (above 10^23)",
        "6PD         : 8.72e+24; 10^25 / estimate = 1.147", "38%: 9.07e+24; 10^25 / estimate = 1.103",
        "50%: 1.12e+25; 10^25 / estimate = 0.895", "differ by 1.056x", "day 28.6 of 25",
        "apply 276 days later", "2.91e+24 FLOP, 6.9T tokens", "6.72e+24, 10^25 / estimate = 1.488")
    has(SOL, "$6.30\\times10^{24}$ by $6PD$; $6.65\\times10^{24}$ at 38\\,\\% and $8.75\\times10^{24}$ at 50",
        "$4.20\\times10^{23}$", "$2.00\\times10^{24}$", "$6.72\\times10^{24}$ FLOP of parameter updates",
        "$8.72\\times10^{24}$ by $6PD$, 1.147", "$9.07\\times10^{24}$ at 38\\,\\%, 1.103", "$1.12\\times10^{25}$ at 50\\,\\%, 0.895",
        "1.056 times", "day 28.6", "276 days", "$2.91\\times10^{24}$ FLOP, about 6.9T", "1.488 times below")
