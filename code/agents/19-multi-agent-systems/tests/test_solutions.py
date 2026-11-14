"""Every number in chapter 19's solutions: each exercise script runs, and its output holds the
numbers the solution quotes. No torch, nothing trained: each script takes 3 to 10 seconds."""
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
    "ex1_one_company.py": (
        ["n=1 split=same: right 90/100, facts right 90/100, 2,884 input tokens",
         "n=2 split=same: right 90/100, facts right 90/100, 5,587 input tokens",
         "n=2 split=pages: right 93/100, facts right 93/100, 5,236 input tokens",
         "n=3 split=pages: right 93/100, facts right 93/100, 5,931 input tokens"],
        ["90 one-company questions of 100 for 2\\,884 tokens", "the same 90 for 5\\,587",
         "answer 93 for 5\\,236", "the same 93 for 5\\,931"]),
    "ex2_steps.py": (
        ["steps= 3: right 56/100, facts right 354/400, 5,060 input tokens and 5.8 s",
         "steps= 4: right 56/100", "steps= 5: right 71/100, facts right 370/400, 11,085 "
         "input tokens and 9.0 s", "steps=10: right 71/100"],
        ["56 questions right, 5\\,060 tokens and 5.8 seconds", "and still 56",
         "71 right for 11\\,085 tokens and 9.0 seconds"]),
    "ex3_cap.py": (
        ["chars=90: right 0/100", "chars=100: right 71/100, facts right 370/400, 9,857",
         "chars=120: right 71/100", "chars=None: right 71/100"],
        ["answers no question; at 100 and 120, and not cut, it answers 71, for 9\\,857"]),
    "ex4_version.py": (
        ["runs by companies in the notes {4: 100}; right 71/100; 2.13 writes a subagent; "
         "31,235 input tokens a question"],
        ["a subagent makes 2.13 writes", "a question costs 31\\,235 tokens", "71 questions"]),
    "ex5_first.py": (
        ["by pages    : right 78/100", "one a report: right 71/100"],
        ["Weighed by pages, the team answers 78 questions; with one vote a report, 71"]),
    "ex6_mixed.py": (
        ["four         : right 91/120, 13,682 input tokens and 11.0 s",
         "one a company: right 91/120, 9,718 input tokens and 8.7 s"],
        ["Both leads answer 91 questions of 120",
         "13\\,682 tokens and 11.0 seconds", "9\\,718 tokens and 8.7 seconds"]),
    "ex7_check.py": (
        ["right 78/100, facts right 378/400, 13,690 input tokens and 14.1 s",
         "right 71/100, facts right 370/400, 11,085 input tokens and 9.0 s",
         "right 78/100, facts right 378/400, 20,012 input tokens and 9.2 s"],
        ["answers 78 questions for 13\\,690 tokens and 14.1 seconds",
         "four subagents 71 for 11\\,085 and 9.0, eight on split pages 78 for 20\\,012 and 9.2"]),
    "ex8_clear.py": (
        ["keep=None: right 71/100, facts right 370/400, 25,465",
         "keep=8: right 71/100, facts right 370/400, 20,955",
         "keep=4: right 71/100, facts right 370/400, 15,924",
         "keep=2: right 71/100, facts right 370/400, 12,655 input tokens and 24.9 s"],
        ["sends 25\\,465 tokens", "the last 8, 20\\,955; the last 4, 15\\,924; the last 2, "
         "12\\,655", "24.9 seconds a question"]),
    "pb_second.py": (
        ["page 1: right 0.925 of 400 subagent runs, 2,608 input tokens each",
         "page 2: a year found for 355 of 400, right 0.941; 2,046 tokens each",
         "the lead: 654 input tokens a question, its system prompt 63",
         "1200 of 1200 pages fetched again; page 1 and page 2: 0 pages in common",
         "all pages agree on page 1: 295 of 400, right 1.000; the others right 0.714, "
         "pooled 0.790",
         "4 subagents                 p=0.925  p^4=0.732  tokens  11,084  right per 100k "
         "tokens 6.60",
         "8 subagents, pages          p=0.945  p^4=0.797  tokens  19,268  right per 100k "
         "tokens 4.14",
         "4, then the doubtful again  p=0.945  p^4=0.797  tokens  13,560  right per 100k "
         "tokens 5.88",
         "1 page a company: right 56/100,   8,285 tokens, right per 100k tokens 6.76",
         "3 pages a company: right 71/100,  25,465 tokens, right per 100k tokens 2.79"],
        ["0.925 of 400 runs", "355 of 400, right 0.941", "2\\,608 tokens on the first page, "
         "2\\,046 on the second", "654 tokens a question, of which 63", "1\\,200 of 1\\,200",
         "295 of 400, and all 295 are right", "0.714 alone, 0.790 pooled",
         "$0.925^4 = 0.732$", "11\\,084 tokens", "0.797 of questions, 19\\,268 tokens",
         "0.797, 13\\,560 tokens", "6.60 right answers per 100\\,000 tokens, against 5.88 and "
         "4.14", "56 right, 8\\,285 tokens, 6.76", "71, 25\\,465 tokens, 2.79"]),
}


@pytest.mark.parametrize("script", sorted(CASES))
def test_solution(script):
    out = subprocess.run([sys.executable, str(EXERCISES / script)], capture_output=True,
                         text=True, cwd=EXERCISES, check=True, timeout=120).stdout
    lines, phrases = CASES[script]
    for line in lines:
        assert line in out, line
    for p in phrases:
        assert p in SOL, p


def test_derived():
    """The arithmetic the problem's solution does on the printed numbers."""
    assert round(654 / 11_084 * 100) == 6
    assert round(0.925 ** 4, 3) == 0.732
    assert round((13_560 - 11_084) / (0.797 - 0.732), -3) == 38_000
    assert round((19_268 - 11_084) / (0.797 - 0.732), -3) == 126_000
    values = {"one": 0.56e5 - 8_285, "four": 0.71e5 - 11_085, "eight": 0.78e5 - 20_012,
              "check": 0.78e5 - 13_690}
    assert [round(v) for v in values.values()] == [47_715, 59_915, 57_988, 64_310]
    for v in values.values():
        assert f"{round(v):,}".replace(",", "\\,") in SOL
