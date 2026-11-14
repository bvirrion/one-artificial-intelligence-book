"""Every number in chapter 14's solutions, checked against the exercise scripts' output. All read the
hand-typed tables or fixed inputs, so all are exact everywhere."""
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
    has(run("ex1_asof.py"), "2024-07-05   1 complaint(s) into kadrey    proceedings 21 -> 20",
        "2025-04-03  12 complaint(s) into mdl3143   proceedings 24 -> 13",
        "2025-05-06   1 complaint(s) into mdl3143   proceedings 13 -> 12",
        "2025-11-04   1 complaint(s) into disney    proceedings 12 -> 11")
    has(SOL, "(21 to 20 proceedings)", "(24 to 13)", "(13 to 12)", "(12 to 11)", "fell by 11, not 12")
    has(run("ex2_settlement.py"), "$    3,109", "$    2,899", "4.15x", "$   0.362bn", "$   72.37bn", "2.07%",
        "6.77%")
    has(SOL, "\\$3,109 per work", "\\$2,899 after", "6.77\\,\\%", "4.15 times", "\\$0.362 billion",
        "\\$72.37 billion", "2.07\\,\\%")
    has(run("ex3_optout.py"), "/                        asked not     allowed     allowed",
        "/archive/2019.html       asked not     allowed   asked not",
        "/drafts/next.html        asked not   asked not   asked not")
    has(run("ex4_overlap.py"), "one word changed  longest run of shared words 14   4-grams kept  78.9%",
        "close paraphrase  longest run of shared words  8   4-grams kept  26.3%",
        "same idea         longest run of shared words  1   4-grams kept   0.0%")
    has(SOL, "run of 14 shared words and 78.9\\,\\%", "keeps 8 and 26.3\\,\\%", "keeps 1 and 0.0\\,\\%")
    out = run("ex5_wait.py")
    has(out, "Thomson Reuters v. ROSS      first complaint 2020  first ruling 2025-02-11",
        "Kadrey v. Meta               first complaint 2023  first ruling 2023-11-20",
        "Disney v. Midjourney         first complaint 2025  first ruling none read")
    assert out.count("none read") == 5
    has(run("ex6_matrix_dates.py"), "2024-12-31  acqui 0/0/0  train 0/0/0  model 1/1/0  outpu 1/0/0  cmi 2/0/0  total 5",
        "2025-06-30", "total 17", "total 24", "total 26")
    has(SOL, "held 5 rulings", "By mid-2025 it held 17, at the end of 2025 24, and on the day of reading 26")
    has(run("ex7_stage.py"), "pleading               for defendant  7  for plaintiff  6  mixed  1",
        "summary judgment       for defendant  4  for plaintiff  2  mixed  0",
        "judgment               for defendant  0  for plaintiff  2  mixed  0",
        "appeal                 for defendant  1  for plaintiff  1  mixed  0")
    has(SOL, "Fourteen of the 26 rulings came at the pleading stage (7 for defendants, 6 for plaintiffs, 1 mixed)",
        "6 on summary judgment, 1 after trial, 2 in judgments")
    has(run("ex8_weights.py"), "per ruling:     0.538 for defendants (26 rulings)",
        "Counter({'defendant': 5, 'plaintiff': 3, 'split': 1}) (9 proceedings)",
        "{'bartz': 'defendant', 'kadrey': 'defendant', 'mdl3143': 'plaintiff', 'ross': 'plaintiff'}")
    has(SOL, "0.538 of the 26", "5 of 9 lean to defendants, 3 to plaintiffs and 1 is split")


def test_problem():
    out = run("pb_matrix.py")
    has(out, "R14  bartz", "R15  bartz", "R13  bartz", "R16  kadrey", "R26  ross    3d Cir.", "R19  getty",
        "R20  gema", "R21  gema", "cmi: none", "binds: district courts of the 3d Circuit")
    assert out.count("binds:") == 8
    has(SOL, "\\textbf{1.} Eight", "CMI: none", "training 2 for defendants and 1 for plaintiffs")
