"""Every number in chapter 24's solutions: each exercise script runs, and its output holds the
numbers the solution quotes. Stand-ins on a simulated clock, a few seconds each."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
EXERCISES = HERE / "exercises"
SOL = " ".join((ROOT / f"parts/agents/solutions/{HERE.name}.tex").read_text(encoding="utf8")
               .split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)

CASES = {
    "ex1_spread.py": (
        ["spread 0.2: another critical path in 0.002 of turns; p95 in sequence 2.38 s, in "
         "parallel 1.42 s", "spread 0.4: another critical path in 0.072 of turns; p95 in "
         "sequence 2.94 s, in parallel 1.82 s", "spread 0.8: another critical path in 0.240 of"
         " turns; p95 in sequence 5.03 s, in parallel 3.55 s"],
        ["in 0.002 of turns, and the p95 is 2.38 seconds in sequence against 1.42 in parallel;"
         " at 0.4, 0.072, 2.94 and 1.82; at 0.8, 0.240, 5.03 and 3.55"]),
    "ex2_needs.py": (
        ["{'policy': ('orders',)}                         : 1.15 s, account -> orders -> "
         "shipment", ": 1.75 s, account -> orders -> shipment -> help"],
        ["the tools still take 1.15 seconds", "account, orders, shipment, help, 1.75 seconds"]),
    "ex3_workers.py": (
        ["1 workers: 2.00 s", "2 workers: 1.40 s", "3 workers: 1.15 s", "5 workers: 1.15 s"],
        ["One worker takes 2.00 seconds, the sum; two take 1.40; three, four and five take "
         "1.15"]),
    "ex4_hedge.py": (
        ["hedge after None: p50 0.534, p95 2.258, p99 2.475 s; extra calls 0.000",
         "hedge after 1.0 : p50 0.533, p95 1.259, p99 1.477 s; extra calls 0.011",
         "hedge after 0.6 : p50 0.535, p95 0.900, p99 1.086 s; extra calls 0.050",
         "hedge after 0.4 : p50 0.531, p95 0.758, p99 0.902 s; extra calls 0.242"],
        ["a p50 of 0.534 seconds, a p95 of 2.258 and a p99 of 2.475", "1.259 and 1.477 at the"
         " p95 and p99, for 1.1\\,\\% extra calls; after 0.6: 0.900 and 1.086 for 5.0\\,\\%; "
         "after 0.4: 0.758 and 0.902 for 24.2\\,\\%"]),
    "ex5_length.py": (
        ["  10 tokens: shown when done   2.73 s; streamed, first word 2.51 s; read to the end"
         "   4.31 s", " 600 tokens: shown when done  17.48 s; streamed, first word 2.51 s; "
         "read to the end 122.31 s", "200 tokens: shown when done   7.49 s",
         "read to the end  42.31 s", "60 tokens: shown when done   3.98 s"],
        ["2.73, 3.98, 7.49 and 17.48 seconds", "4.31, 14.31, 42.31 and 122.31 seconds"]),
    "ex6_odds.py": (
        ["plan asks for the orders in 0.7: saves 0.393 s a turn; wastes 0.399 calls, 0.080 cents",
         "plan asks for the orders in 0.4: saves 0.255 s a turn; wastes 0.709 calls, 0.142 cents",
         "plan asks for the orders in 0.1: saves 0.125 s a turn; wastes 1.007 calls, 0.201 cents"],
        ["saves 0.393 seconds a turn and wastes 0.399 calls, 0.080 cents", "at 0.4, 0.255 "
         "seconds for 0.709 calls, 0.142 cents; at 0.1, 0.125 seconds for 1.007 calls, 0.201"]),
    "ex7_correlated.py": (
        ["k  4: independent p95 0.908, p99 2.389;  shared p95 0.771, p99 2.338",
         "k  8: independent p95 2.265, p99 2.475;  shared p95 0.841, p99 1.476",
         "k 32: independent p95 2.444, p99 2.620;  shared p95 0.993, p99 2.454",
         "k  1: independent p95 0.608, p99 2.193;  shared p95 0.605, p99 2.114"],
        ["from 0.908 seconds at four calls to 2.265 at eight", "up to 32 calls, 0.993"]),
    "ex8_stage.py": (
        ["as in s09               : mean 2.778 s, p99 7.043 s, over 3.2 s 0.140",
         "plan 20 % faster        : mean 2.610 s, p99 6.889 s, over 3.2 s 0.075",
         "tools 20 % faster       : mean 2.507 s, p99 5.912 s, over 3.2 s 0.057",
         "first token 20 % faster : mean 2.673 s, p99 6.936 s, over 3.2 s 0.098",
         "timeout 1 s             : mean 2.697 s, p99 3.868 s, over 3.2 s 0.127"],
        ["2.610, 6.889 and 0.075", "2.507, 5.912 and 0.057", "2.673, 6.936 and 0.098",
         "2.697, 3.868 and 0.127"]),
    "pb_fanout.py": (
        ["e^(0.4 x 1.645) = 2.414 s", "     1   1.256   2.497   3.365      0.010",
         "     2   0.815   1.542   2.692", "     3   0.631   1.203   2.558",
         "     4   0.528   1.064   2.473      0.039", "     5   0.464   2.105   2.422      0.049",
         "     6   0.417   2.174   2.380      0.059", "    16   0.260   2.152   2.233",
         "lowest p95: 1.064 s at 4 shards", "from k = 6"],
        ["$1.25\\,e^{0.4 \\times 1.645} = 2.414$", "the simulated p95 is 2.497",
         "$k = 1$: 1.256, 2.497, 3.365; 2: 0.815, 1.542, 2.692; 3: 0.631, 1.203, 2.558; 4: "
         "0.528, 1.064, 2.473; 5: 0.464, 2.105, 2.422; at 16: 0.260, 2.152, 2.233",
         "$1 - 0.99^6 = 0.059$", "the chance of a timeout is 0.049"]),
}


def test_derived():
    assert round(2.258, 3) == 2.258 and round(0.201 / 0.125, 1) == 1.6
    assert round(0.080 / 0.393, 2) == 0.2 and round(3.868 / 7.043, 2) == 0.55
    assert round(1.25 * 2.718281828 ** (0.4 * 1.645), 3) == 2.414
    assert round(1 - 0.99 ** 20, 2) == 0.18


@pytest.mark.parametrize("script", sorted(CASES))
def test_solution(script):
    out = subprocess.run([sys.executable, str(EXERCISES / script)], capture_output=True,
                         text=True, cwd=EXERCISES, check=True, timeout=300).stdout
    lines, phrases = CASES[script]
    for line in lines:
        assert line in out, line
    for p in phrases:
        assert p in SOL, p
