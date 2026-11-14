"""Every number in chapter 14's solutions: each exercise script runs, and its output holds the
numbers the solution quotes; the weekend problem's arithmetic is recomputed."""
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
    check(run("ex1_held_out.py"),
          ["plain descriptions, written from: right tool 0.367",
           "plain descriptions, new words   : right tool 0.333",
           "clear descriptions, written from: right tool 0.800",
           "clear descriptions, new words   : right tool 0.444"],
          ["the three-word descriptions score 0.367 and the clear ones 0.800",
           "0.333 and 0.444", "from 0.433 to 0.111"])
    assert round(0.800 - 0.367, 3) == 0.433 and round(0.444 - 0.333, 3) == 0.111
    check(run("ex2_signals.py"),
          ["plain: shared words weigh    0.0: right tool 0.442",
           "plain: shared words weigh 1000.0: right tool 0.250",
           "clear: shared words weigh    0.0: right tool 0.671",
           "clear: shared words weigh    1.0: right tool 0.792"],
          ["meaning alone gives 0.442", "to 0.358, 0.325 and 0.250",
           "meaning alone gives 0.671 and any weight on shared words 0.792"])
    check(run("ex3_read_write.py"),
          ["What is the city of Feven? -> change_city {'name': 'Feven', 'city': 'Feven'}",
           "160 requests to read; 10 would go to a tool that writes"],
          ["Of 160 requests to read, 10 go to a tool that writes"])


def test_ex4_ex5_ex6():
    check(run("ex4_rate.py"),
          ["rate 0.1: loose {'ran on a mistake': 7, 'refused': 14, 'right': 179}, customers 32",
           "rate 0.5: loose {'ran on a mistake': 31, 'refused': 67, 'right': 102}, customers 39",
           "rate 0.5: tight {'refused': 98, 'right': 102}, customers 29"],
          ["let 7, 20 and 31 calls run", "raise on 14, 41 and 67", "to 32, 38 and 39",
           "Tight schemas refuse 21, 61 and 98"])
    check(run("ex5_suggest.py"),
          ["suggestion and list   fixed 61 of 61, 1.13 retries, 62.2 tokens",
           "list only             fixed 57 of 61, 1.65 retries, 64.3 tokens",
           "field and value only  fixed 57 of 61, 1.65 retries, 27.4 tokens"],
          ["fixes all 61 in 1.13 retries", "57 in 1.65, at 64.3", "57 in 1.65, at 27.4"])
    check(run("ex6_page.py"),
          ["page of   5: first page    219 tokens; all  77 pages  17,436 tokens",
           "page of 400: first page 14,196 tokens; all   1 pages  14,196 tokens"],
          ["219, 759, 1\\,864, 3\\,722 and 14\\,196", "17\\,436 in 77 pages",
           "14\\,326 in 4 and 14\\,196 in 1"])


def test_ex7_ex8():
    check(run("ex7_names.py"),
          ["names only                 : right tool 0.450",
           "plain description, no name : right tool 0.292",
           "clear description, no name : right tool 0.750"],
          ["Names alone give 0.450", "without names 0.292", "without names 0.750",
           "the names add 0.042"])
    check(run("ex8_granularity.py"),
          ["  actions : 58 calls, 9 the wrong order", "  workflow: 29 calls, 0 the wrong order",
           "4,928 tokens"],
          ["take 58 calls for the 29 customers and cancel the wrong order 9 times",
           "4\\,928 tokens"])


def test_problem():
    out = run("pb_fifty.py")
    check(out, ["   50 tools: 0.908", "  100 tools: 0.875",
                "error = -0.073 + 0.0411 ln(n); 0.05 at n = 20, 0.10 at n = 66",
                "Part II: at 50 tools, 46 wrong of 500: {'same kind': 46}",
                "Part III: 50 schemas 7,291 tokens a request, 146 a tool",
                "  k= 3: right tool among them 0.996, schemas 437 tokens"],
          ["-0.073 + 0.0411 \\ln n$", "46 of 500 requests go wrong",
           "7\\,291 tokens for 50 schemas", "0.908, 0.996, 1.000 and 1.000"])
    assert 9 * 7291 == 65619 and "65\\,619" in SOL
