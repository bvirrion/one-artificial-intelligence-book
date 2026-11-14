"""Every number in chapter 16's solutions, checked against the exercise scripts' output. All read
the hand-typed tables or fixed inputs, so all are exact everywhere."""
import subprocess
import sys
from pathlib import Path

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
    has(run("ex1_items.py"), "radnuc     results 1  described 0  not run 2  absent 3",
        "chem       results 2  described 1  not run 2  absent 1", "cyber      results 4")
    has(SOL, "1 card with results, 2 that say it was not run and 3 where it is absent")
    has(run("ex2_confusion.py"), "true yes 29  false yes 5  false no 9  true no 17",
        "precision 0.853  recall 0.763  agreement 0.767")
    has(SOL, "29 true yes, 5 false yes, 9 false no and 17 true no", "precision 0.853, recall 0.763")
    has(run("ex3_signers.py"), "as printed:  2023 7  Seoul 20  both 6  2023 only: Inflection",
        "one spelling: 2023 7  Seoul 20  both 7  2023 only: none", "xAI              2023 no   Seoul yes")
    has(SOL, "7 companies signed in 2023, 20 at Seoul, 6 both", "all 7 signatories of 2023")
    has(run("ex4_rmf.py"), "per subcategory 3.31", "per subcategory 2.17", "22 (30.6%)  actions 72 (34.0%)")
    has(SOL, "3.31", "MAP the fewest, 2.17", "30.6\\,\\% of the subcategories and 34.0\\,\\%")
    has(run("ex5_involvement.py"), "yes        14 reports: Anthropic, OpenAI",
        "no          3 reports: Alibaba, DeepSeek", "not stated  4 reports: DeepSeek, Moonshot AI, Z.ai")
    has(SOL, "14 reports were made", "3 without it", "for 4 the page does not say")
    has(run("ex6_negation.py"), "disagreements: 17 of 60")
    has(SOL, "17 of 60 cells")
    has(run("ex7_access.py"), "(28 days after)", "(13 days after)", "( 0 days after)",
        "access from about 2025-03-26")
    has(SOL, "28 days after", "13 days after", "about 26~March 2025")
    has(run("ex8_weights.py"), "results only    claude4 8  o3 8  gemini25pro 7  grok4 6",
        "described half  claude4 8  gemini25pro 8  o3 8  grok4 7",
        "said counts     gemini25pro 9.5  claude4 9  grok4 8.5  o3 8.5  llama4 5  r1-0528 0")
    has(SOL, "Gemini 2.5 Pro leads with 9.5", "Claude~4 and o3 tie at 8")


def test_problem():
    out = run("pb_audit.py")
    has(out, "20 claims: 7 checkable, 5 partial, 8 with no support; outside testers in 3",
        "checkable-claim share: 35%", "sections with no checkable claim: chem, data, framework, limits")
    has(SOL, "\\textbf{6.} 7:", "\\textbf{7.} 5:", "\\textbf{8.} 8:", "\\textbf{9.} 3:",
        "a checkable-claim share of 35\\,\\%", "9 of 20, 45\\,\\%")
