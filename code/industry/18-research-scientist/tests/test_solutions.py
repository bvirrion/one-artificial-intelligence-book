"""Every number in chapter 18's solutions, checked against the exercise scripts' output. All read
the derived or typed tables or fixed inputs, so all are exact everywhere."""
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
    out = run("ex1_rules.py")
    assert out.count(" yes ") == 7
    has(out, "chemistry or a related field                   yes  required", "yes  not asked")
    has(SOL, "disagree on six of seven")
    has(run("ex2_definitions.py"), "required list only                 4 of 51     8%",
        "+ unmarked lists                   4 of 51     8%", "+ accepted with an alternative    10 of 51    20%",
        "+ preferred                       15 of 51    29%", "any line naming a doctorate       16 of 51    31%")
    has(SOL, "4 of 51, 8\\,\\%", "10, 20\\,\\%", "15, 29\\,\\%", "16, 31\\,\\%")
    has(run("ex3_evidence.py"), "ratio  3.2", "a degree               scientists  35%  engineers  12%  ratio  2.9",
        "ratio  2.4", "years of experience    scientists  22%  engineers  22%  ratio  1.0",
        "publications, research scientist: Anthropic 10, OpenAI 3, Scale AI 5",
        "publications, research engineer: Anthropic 7, OpenAI 1, Cohere 3, Scale AI 1")
    has(SOL, "3.2 (8\\,\\% against 2\\,\\%)", "2.9 and publications at 2.4", "10 of 17", "3 of 28")
    has(run("ex4_growth.py"), "2026:    25,439", "2028:    35,367", "2030:    49,169 submissions,    49,957 reviewers",
        "growth used: 17.9% a year")
    has(SOL, "17.9\\,\\% a year", "25,439 submissions in 2026, 35,367 in 2028 and 49,169 in 2030",
        "49,957 reviewers")
    has(run("ex5_noise.py"), "rho 0.53; paper 53%", "rho 0.56; paper 56%")
    has(SOL, "0.53 for 2014 and 0.56 for 2021", "53\\,\\% and 56\\,\\%")
    has(run("ex6_selective.py"), "acceptance  25%: the other committee accepts 51.3%",
        "acceptance  10%: the other committee accepts 36.1%", "acceptance  50%: the other committee accepts 68.8%")
    has(SOL, "51.3\\,\\%", "at 10\\,\\%, 36.1\\,\\%", "at 50\\,\\%, 68.8\\,\\%")
    has(run("ex7_load.py"), "= 4.1 reviews a paper", "2023: at 4 reviews a paper, 3.8", "2024: at 4 reviews a paper, 4.6",
        "2025: at 4 reviews a paper, 3.9")
    has(SOL, "= 4.1$ reviews a paper", "3.8 papers in 2023, 4.6 in 2024 and 3.9 in 2025")
    has(run("ex8_families.py"), "doctorate named as asked in 15 (29%)", "doctorate named as asked in 6 (7%)")
    has(SOL, "15 of 51 postings, 29\\,\\%", "6 of 82, 7\\,\\%")


def test_problem():
    out = run("pb_publication.py")
    has(out, "NeurIPS-like: rate 25%, rho 0.56, threshold 0.674 sd; the other committee accepts 51.3%",
        "good paper rejected once 19.3%, rejected twice 4.6% (if the two rejections were independent of quality: 3.7%)",
        "any paper accepted within 1, 2, 3 tries: 25.0%, 37.2%, 44.8%",
        "accepted a year: 1.34 for an average writer, 2.96 for one whose papers are all good;",
        "papers written for two accepted: 4.5",
        "good paper rejected once 21.3%, rejected twice 5.4%",
        "good paper rejected once 26.3%, rejected twice 8.3%",
        "accepted a year: 1.13 for an average writer, 2.92",
        "good paper rejected once 14.0%, rejected twice 2.5%")
    has(SOL, "\\textbf{6.} 19.3\\,\\%", "\\textbf{7.} 4.6\\,\\%", "0.674 standard deviations", "is 3.7\\,\\%",
        "21.3\\,\\% and 5.4\\,\\%", "26.3\\,\\% and 8.3\\,\\%", "14.0\\,\\% and 2.5\\,\\%",
        "25.0\\,\\%, 37.2\\,\\% and 44.8\\,\\%", "1.34 a year", "2.96", "falls to 1.13", "2.92", "4.5 papers")
    assert round(0.1 * 0.046 / (1 - 0.372), 3) == 0.007 and "about 0.7\\,\\%" in SOL
    assert round(1.34 - 1.13, 2) == 0.21 and round(2.96 - 2.92, 2) == 0.04
