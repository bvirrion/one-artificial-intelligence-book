"""Every number in chapter 11's solutions, checked against the exercise scripts' output. All read hand-typed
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
    has(run("ex1_stages.py"), "2,664K  95.55%  $5.328M", "119K   4.27%  $0.238M", "5K   0.18%  $0.010M",
        "180.0K GPU-hours")
    has(SOL, "95.55\\,\\%", "\\$5.328M", "4.27\\,\\% and post-training 0.18\\,\\%", "\\$0.238M and \\$0.010M",
        "180.0K GPU-hours per trillion")
    has(run("ex2_family.py"), "39.30M GPU-hours: $78.6M, $180.4M, $217.7M", "8B     3.7%", "70B   17.8%",
        "405B  78.5%", "0.288 kg", "0.291 kg", "0.290 kg")
    has(SOL, "39.30M GPU-hours cost \\$78.6M", "\\$180.4M", "\\$217.7M", "3.7\\,\\%", "17.8\\,\\%", "78.5\\,\\%",
        "0.288, 0.291 and 0.290")
    has(run("ex3_implied.py"), "$5.512", "$15.37M", "2.76 x", "1.20 x", "1.00 x")
    has(SOL, "\\$5.512", "\\$15.37M, 2.76 times", "1.20 times our base and 1.00 times")
    has(run("ex4_mfu.py"), "MFU 38%: pre-training 28.07M GPU-hours, 91.0% of the card's; 9.0% left",
        "MFU 43%: pre-training 24.81M GPU-hours, 80.4% of the card's; 19.6% left")
    has(SOL, "28.07M GPU-hours, 91.0\\,\\%", "leaving 9.0\\,\\%", "24.81M, 80.4\\,\\%, leaving 19.6\\,\\%")
    has(run("ex5_ramp.py"), "day   0: $ 94.53M, 93.2%", "day  30: $ 88.76M, 87.5%", "day  60: $ 81.22M, 80.1%",
        "day 120: $ 65.42M, 64.5%", "day 240: $ 33.35M, 32.9%")
    has(SOL, "\\$94.53M", "\\$88.76M", "\\$81.22M", "\\$65.42M", "\\$33.35M", "93.2, 87.5, 80.1, 64.5 and 32.9")
    has(run("ex6_together.py"), "independent: P10 $83.4M, P50 $114.9M, P90 $154.1M, P90/P10 1.85",
        "together   : P10 $55.6M, P50 $112.6M, P90 $201.4M, P90/P10 3.62")
    has(SOL, "P10 \\$83.4M, P50 \\$114.9M and P90 \\$154.1M, a ratio of 1.85",
        "\\$55.6M, \\$112.6M and \\$201.4M, a ratio of 3.62")
    has(run("ex7_scale.py"), "55.19 x", "8.31 x", "3.62 x", "3.15 x", "3.11 x", "fixed lines $52.09M",
        "large-run limit 3.10 x", "multiplier 4 at a final run of $57.9M")
    has(SOL, "55.19", "8.31", "3.62 at", "3.15 at", "3.11 at", "settles at 3.10", "\\$52.09M", "\\$57.9M")
    has(run("ex8_rounding.py"), "$5.5750M", "$5.5770M", "15.43T", "15.84T", "15.6T tokens give 3.791e+25")
    has(SOL, "\\$5.5750M to \\$5.5770M", "15.43T to 15.84T", "$3.791\\times10^{25}$")


def test_problem():
    out = run("pb_full_bill.py")
    has(out, "GPU-hours: 408.5M", "141,839", "1.173: base $3.91", "base: $1,597.8M", "low price: $696.2M",
        "$5,005.4M, 3.13 x", "experiments, $3,195.7M", "P10 $3,376M, P50 $4,885M, P90 $6,720M",
        "P10 2.74, P50 3.47, P90 4.41", "experiments $4,794M, gpu_hour_price $3,820M", "$0.5433 a million",
        "$158.9M a year, 0.03 x", "$1,588.5M a year, 0.32 x", "final run $2,130.5M")
    has(SOL, "408.5M GPU-hours", "141\\,839 GPUs", "By 1.173", "\\$3.91", "\\$1\\,597.8M", "\\$696.2M",
        "\\$5\\,005.4M", "3.13 times", "\\$3\\,195.7M", "P10 \\$3\\,376M, P50 \\$4\\,885M, P90 \\$6\\,720M",
        "P10 2.74, P50 3.47, P90 4.41", "\\$4\\,794M", "\\$3\\,820M", "\\$0.5433", "\\$158.9M a year, 0.03 times",
        "\\$1\\,588.5M a year, 0.32 times", "\\$2\\,130.5M", "3.47 times its final run at the median, 2.74 to 4.41")
    assert round(5e26 / 3.286e24) in range(140, 160) and "about 150 times" in SOL
    assert round(1597.8 / 5005.4, 2) == 0.32 and "the final run is about a third" in SOL
