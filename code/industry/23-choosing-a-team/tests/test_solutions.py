"""Every number in chapter 23's solutions, checked against the exercise scripts' output. Exercises
1-3 and 5-8 read typed or derived tables or fixed inputs and are exact everywhere; exercise 4 and
the problem's simulated columns draw seeded paths (reference)."""
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
EXERCISES = HERE / "exercises"
SOL = " ".join((ROOT / f"parts/industry/solutions/{HERE.name}.tex").read_text(encoding="utf8").split())


def run(script):
    return subprocess.run([sys.executable, script], capture_output=True, text=True, cwd=EXERCISES,
                          check=True, timeout=600).stdout


def has(out, *strings):
    for s in strings:
        assert s in out, s


def test_exercises():
    has(run("ex1_cliff.py"), "the twelfth month is worth   125,000", "the twelfth month is worth   216,667",
        "B with a six-month cliff, at month 11:   366,667")
    has(SOL, "worth \\$125,000", "worth \\$216,667", "\\$366,667 at month 11 instead of \\$183,333")
    has(run("ex2_refresh.py"), "refresh       0: y1  100k  y2  100k  y3  100k  y4  100k  y5    0k",
        "refresh 100,000: y1  100k  y2  125k  y3  150k  y4  175k  y5  100k  y6  100k")
    has(SOL, "\\$125,000, \\$150,000 and \\$175,000")
    has(run("ex3_schedule.py"), "even         m12  200k  m24  400k  m36  600k",
        "back-loaded  m12   40k  m24  160k  m36  480k  m48  800k")
    has(SOL, "\\$400,000 of B's grant and the back-loaded one \\$160,000", "\\$480,000 against \\$600,000",
        "\\$240,000")
    has(run("ex5_hazard.py"), "event within 7 years 30%; B expected  1041k; grant needed  2652k",
        "event within 7 years 68%; B expected  1344k; grant needed  1177k",
        "event within 7 years 92%; B expected  1534k; grant needed   872k",
        "event within 7 years 99%; B expected  1594k; grant needed   806k")
    has(SOL, "30, 68, 92 and 99\\,\\%", "\\$1,041,000, \\$1,344,000, \\$1,534,000 and \\$1,594,000",
        "\\$2,652,000, \\$1,177,000, \\$872,000 and \\$806,000")
    has(run("ex6_tender.py"), "2026 tender over 2025 repurchase: 4.62x")
    has(SOL, "4.62 times")
    has(run("ex7_terms.py"), "7 firms; a cliff or a frequency stated by 2",
        "Amazon     RSU                            yes         -       yes         -")
    has(run("ex8_postings.py"), "Anthropic  salary range  78%  equity mentioned   1%",
        "OpenAI     salary range  78%  equity mentioned  77%", "xAI        salary range  28%  equity mentioned  31%",
        "Cohere     salary range  70%  equity mentioned  62%", "Scale AI   salary range  64%  equity mentioned  64%")
    has(SOL, "78\\,\\% of Anthropic's and OpenAI's postings, 70\\,\\% of Cohere's, 64\\,\\% of Scale AI's and 28\\,\\%",
        "77\\,\\% of OpenAI's, 64\\,\\% of Scale AI's, 62\\,\\% of Cohere's, 31\\,\\% of xAI's and 1\\,\\%")


@pytest.mark.reference
def test_seeded_exercise():
    has(run("ex4_volatility.py"), "volatility 30%: mean  1599k  P50  1467k  P10  1109k",
        "volatility 60%: mean  1597k  P50  1188k  P10   883k", "volatility 90%: mean  1589k  P50   957k  P10   816k")
    has(SOL, "\\$1,599,000, \\$1,597,000 and \\$1,589,000", "from \\$1,467,000 to \\$1,188,000 and \\$957,000",
        "from \\$1,109,000 to \\$883,000 and \\$816,000")


def test_problem():
    out = run("pb_compare.py")
    has(out, "headline: C1 370k  C2 405k  C3 470k", "month  6: C1  140.0k  C2  190.8k  C3   85.0k",
        "month 11: C1  256.7k  C2  349.8k  C3  155.8k", "month 12: C1  370.0k  C2  381.6k  C3  302.6k",
        "month 24: C1  762.5k  C2  763.3k  C3  605.3k", "month 48: C1 1615.0k  C2 1526.6k  C3 1210.6k",
        "leader changes: month 6: C1 -> C2; month 27: C2 -> C1; month 29: C1 -> C2; month 30: C2 -> C1",
        "C1 minus C2 at months 24, 27, 29, 30: -781, 7,559, -1,881, 15,899",
        "C1's refreshes vested by month 48: 135,000", "C3's grant for C1's expected four years: 2,114,651",
        "needs a chance above 28% a year", "chance of an event in 7 years 87%", "chance of an event in 7 years 44%",
        "the ranking changes at month 30, and the leader from then on is C1")
    has(SOL, "C1 \\$370,000, C2 \\$405,000, C3 \\$470,000", "C2 \\$190,800", "\\$381,600, \\$302,600",
        "C1 \\$762,500, C2 \\$763,300, C3 \\$605,300", "\\$135,000", "C2 87\\,\\%, C3 44\\,\\%",
        "C1 \\$1,615,000, C2 \\$1,526,600, C3 \\$1,210,600", "About \\$2.11 million", "\\$7,559 ahead",
        "\\$1,881 at month 29", "\\$15,899 ahead", "More than 28\\,\\% a year", "13\\,\\% and 56\\,\\%")


@pytest.mark.reference
def test_problem_seeded():
    has(run("pb_compare.py"), "mean   1609k, P10   1311k", "mean   1536k, P10    920k", "mean   1181k, P10    680k")
    has(SOL, "C1 \\$1,311,000, C2 \\$920,000, C3 \\$680,000", "C1 \\$1,609,000 against \\$1,615,000",
        "C2 \\$1,536,000 against \\$1,526,600", "C3 \\$1,181,000 against \\$1,210,600")
