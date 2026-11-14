"""Every number in chapter 13's solutions: each exercise script runs, and its output holds the
numbers the solution quotes; the arithmetic of the weekend problem is recomputed."""
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
EXERCISES = HERE / "exercises"
SOL = " ".join((ROOT / f"parts/agents/solutions/{HERE.name}.tex").read_text(encoding="utf8")
               .split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script):
    return subprocess.run([sys.executable, str(EXERCISES / script)], capture_output=True,
                          text=True, cwd=EXERCISES, check=True).stdout


def check(out, lines, phrases):
    for line in lines:
        assert line in out, line
    for p in phrases:
        assert p in SOL, p


def test_ex1_ex2_ex3():
    check(run("ex1_caps.py"),
          ["cap  10: input tokens in all     2,880  last prompt    598",
           "cap 100: input tokens in all   244,621  last prompt  4,756"],
          ["spends 2\\,880, 11\\,141, 63\\,820 and 244\\,621", "598, 1\\,036, 2\\,458 and 4\\,756",
           "28.8, 27.9, 25.5 and 24.5", "about 85 times"])
    assert [round(t / c**2, 1) for t, c in ((2880, 10), (11141, 20), (63820, 50),
                                            (244621, 100))] == [28.8, 27.9, 25.5, 24.5]
    assert round(244621 / 2880) == 85
    check(run("ex2_unstuck.py"),
          ["calls alone, no_progress 2   right 30 of 200", "call and result              right 200",
           "never done, call and result: stops after 13 steps, 4,844 tokens"],
          ["against 30 with", "stops after 13 steps and 4\\,844 tokens"])
    check(run("ex3_pages.py"),
          [" 1 sentences a page: steps 11.54  tokens in  3,137  right 200",
           "10 sentences a page: steps  4.99  tokens in  1,070  right 200"],
          ["11.54, 7.89, 6.79, 5.79 and 4.99", "3\\,137, 1\\,697, 1\\,383, 1\\,165 and 1\\,070"])


def test_ex4_ex5():
    check(run("ex4_slip.py"),
          ["slip 0.0: mean  6.79  median   6  90th  10  max  13  within 10 0.910",
           "slip 0.5: mean 12.77  median  10  90th  25  max  45  within 10 0.520"],
          ["6.79, 7.43, 8.97 and 12.77", "the 90th percentile 10, 11, 15 and 25",
           "the maximum 13, 17, 27 and 45", "0.910, 0.850, 0.705 and 0.520"])
    assert (round(12.77 / 6.79, 1), 25 / 10, round(45 / 13, 1)) == (1.9, 2.5, 3.5)
    check(run("ex5_token_budget.py"),
          ["{'max_tokens': 1000}   right 0.345  tokens in a task    712",
           "{'max_tokens': 4000}   right 0.755  tokens in a task  1,962"],
          ["0.345, 0.545 and 0.755, for 712, 1\\,276 and 1\\,962", "0.485, 0.427 and 0.385"])
    assert [round(1000 * s / t, 3) for s, t in ((0.705, 1785), (0.345, 712), (0.545, 1276),
                                                 (0.755, 1962))] == [0.395, 0.485, 0.427, 0.385]


def test_ex6_ex7_ex8():
    check(run("ex6_model_errors.py"),
          ["outcomes {'an error came back': 37, 'another word looked up': 13}",
           "stops {'answer': 43, 'policy_error': 7}", "answers holding 'err': 1"],
          ["in 37 runs an error comes back, and in 13", "Of the 37, 30 answer", "and 7 end"])
    check(run("ex7_latency.py"),
          ["parallel=False  tools in turn 13.74 s  tools at once 13.74 s",
           "parallel=True   tools in turn  9.50 s  tools at once  8.37 s"],
          ["it is 9.50 s with the tools in turn and 8.37 s", "Of the 4.24 s saved"])
    assert round(13.74 - 9.50, 2) == 4.24 and round(3.78 + 926 * 0.0005, 2) == 4.24
    check(run("ex8_fallback.py"),
          ["        4      0.105     0.420", "       12      0.795     0.925"],
          ["to 0.420, 0.660, 0.765, 0.855 and 0.925"])


def test_problem():
    out = run("pb_budget.py")
    check(out, ["mean 8.97, median 7, 90th percentile 15, max 27; all answered right: True",
                "-9.8 + 68.6 k, from 1,794 steps", "    6: 0.435     854  0.509  <- best",
                "V   5,000: budget 15, success 0.905, tokens  2,594",
                "V 100,000: budget 27, success 1.000, tokens  3,091"],
          ["$a = -9.8$, $b = 68.6$", "372, 854 and 1\\,795", "0.509 at 6",
           "15 for 5\\,000, at 0.905 and 2\\,594"])
    rows = {int(m[1]): (float(m[2]), int(m[3].replace(",", "")))
            for m in re.finditer(r"^ +(\d+): (\S+) +([\d,]+)", out, re.M)}
    with_fallback = {4: 0.420, 6: 0.660, 8: 0.765, 10: 0.855, 12: 0.925}
    net = {b: round(s * 5000 - rows[b][1]) for b, s in with_fallback.items()}
    assert net == {4: 1728, 6: 2446, 8: 2511, 10: 2480, 12: 2448}
    assert round(rows[12][0] * 5000 - rows[12][1]) == 1798
    assert all(rows[b][0] * 5000 - rows[b][1] < 1798 for b in (4, 6, 8, 10))
