"""Every number in chapter 26's solutions: each exercise script runs, and its output holds the
numbers the solution quotes. The scripts read EXTRACTOR's answers from chapter 6's cache and
run in seconds once it is warm; ex1 needs no model and is the fast one, the others are
`reference`, since a cold cache retrains EXTRACTOR."""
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
    "ex1_sample.py": (
        [" 10 documents:  6.06 of 11 kinds; seen: pounds 0.25, reply 0.39, us_label 0.25",
         " 30 documents:  9.23 of 11 kinds; seen: pounds 0.60, reply 0.66, us_label 0.51",
         "100 documents: 10.90 of 11 kinds; seen: pounds 0.97, reply 0.98, us_label 0.94"],
        ["Ten documents find 6.06 of the eleven kinds", "0.25, 0.39 and 0.25",
         "thirty find 9.23", "0.60, 0.66 and 0.51", "a hundred find 10.90",
         "0.97, 0.98 and 0.94"]),
    "ex2_after.py": (
        ["first pilot : 11 of 11 met", "second pilot: 9 of 11 met", "the week    : 7 of 11 met"],
        ["11 of 11, by construction; on a second pilot of 200, 9 of 11; on the whole week, 7 of 11",
         "0.995, 0.962, 0.926 and 0.870"]),
    "ex3_demo_size.py": (
        ["demo of  20: straight through 1.000 [0.839, 1.000], open",
         "demo of  50: straight through 0.940 [0.838, 0.979], open",
         "demo of 100: straight through 0.930 [0.863, 0.966], open",
         "demo of 200: straight through 0.940 [0.898, 0.965], open"],
        ["1.000 [0.839, 1.000] on 20 documents, 0.940 [0.838, 0.979] on 50, 0.930 [0.863, "
         "0.966] on 100 and 0.940 [0.898, 0.965] on 200"]),
    "ex4_fixes.py": (
        ["all              0.650        0.704        0.714        0.860",
         "invoice          0.000        0.000        0.000        0.885",
         "chat             0.000        0.000        0.000        0.773",
         "letter           0.870        0.870        0.870        0.901",
         "manifest         0.000        1.000        1.000        1.000",
         "pounds           0.000        0.000        0.286        0.514",
         "reply            0.000        0.000        0.000        0.000",
         "us_label         0.042        0.042        0.042        0.042",
         "chapter 6   : met 5", "+ lines     : met 6", "+ pounds    : met 6",
         "+ retrained : met 7, open 1, missed 5"],
        ["the week from 0.650 to 0.704", "the week to 0.714", "invoices to 0.885, chats to "
         "0.773, letters to 0.901, pounds to 0.514, and the week to 0.860",
         "from 5 to 6, 6 and 7, with one open and five missed", "0.000 and 0.042"]),
    "ex5_route.py": (
        ["t   -inf: sent 0.742, straight through 0.876, wrong sent  92.0",
         "t   -1.0: sent 0.720, straight through 0.903, wrong sent  70.0",
         "t   -0.1: sent 0.635, straight through 0.964, wrong sent  23.0",
         "t  -0.01: sent 0.449, straight through 0.976, wrong sent  11.0"],
        ["0.742 of the records, 0.876 of them straight through, 92.0 wrong records",
         "0.720, 0.903 and 70.0", "0.635, 0.964 and 23.0", "0.449, 0.976 and 11.0"]),
    "ex6_pilot_size.py": (
        ["pilot of  100:  8.93 of 13 decided, all 13 in 0.000",
         "pilot of  200: 10.49 of 13 decided, all 13 in 0.000",
         "pilot of  500: 11.85 of 13 decided, all 13 in 0.155",
         "pilot of 1000: 12.43 of 13 decided, all 13 in 0.470",
         "pilot of 2000: 12.83 of 13 decided, all 13 in 0.830"],
        ["8.93 of the 13 criteria are decided by pilots of 100, 10.49 by 200, 11.85 by 500, "
         "12.43 by 1\\,000 and 12.83 by 2\\,000", "by 0.155 of the pilots of 500, 0.470 of "
         "1\\,000 and 0.830 of 2\\,000"]),
    "ex7_shift.py": (
        ["chat 0.189", "reply 0.094", "this week: 0.650; next quarter, reweighted: 0.501",
         "next quarter, 500 documents read: 0.474"],
        ["predicts 0.501 straight through, against 0.650 this week", "give 0.474"]),
    "ex8_canary.py": (
        ["fixed service, the week: straight through 0.860",
         " 1 weeks,  50 documents: the 0.90 criterion decided 0.175, all 13 0.000",
         " 2 weeks, 100 documents: the 0.90 criterion decided 0.290, all 13 0.000",
         " 4 weeks, 200 documents: the 0.90 criterion decided 0.465, all 13 0.000",
         " 8 weeks, 400 documents: the 0.90 criterion decided 0.645, all 13 0.000",
         "12 weeks, 600 documents: the 0.90 criterion decided 0.880, all 13 0.010"],
        ["straight through 0.860 of the week", "one week in 0.175 of runs, two in 0.290, four "
         "in 0.465, eight in 0.645 and twelve in 0.880", "until twelve weeks, 0.010"]),
    "pb_pilot.py": (
        ["morning pilot: all     straight >= 0.90  n 60  0.967 [0.886, 0.991]  open",
         "morning pilot: email   straight >= 0.80  n  9  0.889 [0.565, 0.980]  open",
         "morning pilot: label   straight >= 0.80  n 17  1.000 [0.816, 1.000]  met",
         "morning pilot: letter  straight >= 0.80  n 13  0.923 [0.667, 0.986]  open",
         "morning pilot: table   straight >= 0.80  n 21  1.000 [0.845, 1.000]  met",
         "morning pilot: weight  weight   >= 0.99  n 60  0.983 [0.911, 0.997]  open",
         "morning pilot: 7 criteria with no data", "from 118 letters",
         "random pilot of  500: every criterion decided in 0.175",
         "random pilot of 1000: every criterion decided in 0.530",
         "random pilot of 2000: every criterion decided in 0.845",
         "random pilot of 3000: every criterion decided in 0.950",
         "random pilot of 4000: every criterion decided in 0.990",
         "stratified,  40 a kind, three times for email, letter,  600 in all: decided in 0.515",
         "stratified,  80 a kind, three times for email, letter, 1200 in all: decided in 0.760",
         "stratified, 120 a kind, three times for email, letter, 1800 in all: decided in 0.970",
         "stratified, 160 a kind, three times for email, letter, 2400 in all: decided in 0.995"],
        ["all documents 0.967 [0.886, 0.991], open", "e-mails 0.889 [0.565, 0.980]",
         "letters 0.923 [0.667, 0.986]", "labels 1.000 [0.816, 1.000] and tables 1.000 "
         "[0.845, 1.000], met", "weights 0.983 [0.911, 0.997], open", "seven have no data",
         "118 letters", "0.175 of random pilots of 500, 0.530 of 1\\,000, 0.845 of 2\\,000, "
         "0.950 of 3\\,000 and 0.990 of 4\\,000", "600 documents, 0.515; 1\\,200, 0.760; "
         "1\\,800, 0.970; 2\\,400, 0.995"]),
}
FAST = {"ex1_sample.py"}


@pytest.mark.parametrize("script", [pytest.param(s, marks=() if s in FAST
                                                 else pytest.mark.reference) for s in sorted(CASES)])
def test_solution(script):
    out = subprocess.run([sys.executable, str(EXERCISES / script)], capture_output=True,
                         text=True, cwd=EXERCISES, check=True, timeout=1800).stdout
    lines, phrases = CASES[script]
    for line in lines:
        assert line in out, line
    for p in phrases:
        assert p in SOL, p


def test_wilson_ends_quoted_in_part_two():
    z2 = 1.959964 ** 2
    assert round(16 / (16 + z2), 3) == 0.806 and round(15 / (15 + z2), 3) == 0.796
    assert round(z2 / (1 + z2), 3) == 0.793
