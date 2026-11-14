"""Every number in chapter 6's solutions, checked against the exercise scripts' output. All read hand-typed
tables, the derived Epoch AI table, or invented data, so all are exact everywhere."""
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
    has(run("ex1_first.py"), "wrong on 3 of 45", "Gemma 4 31B, unlicensed", "Qwen2.5-7B, 800M users",
        "Qwen2.5-7B, 150M users")
    has(SOL, "wrong on 3 of 45 answers again", "Gemma~4 31B on the unlicensed", "Qwen2.5-7B on 800 and on 150")
    out = run("ex2_remote.py")
    has(out, "Llama 3.1 405B  derived model's name must begin with Llama",
        "Gemma 3 27B     licensor may restrict use remotely")
    assert out.count("--") == 7
    has(run("ex3_share.py"), "2018:   9 of  30 open (30.0%)", "2020:  28 of  50 open (56.0%)",
        "2023:  59 of 119 open (49.6%)  unrestricted 22, restricted 19", "2024:  39 of  99 open (39.4%)  "
        "unrestricted 15, restricted 14", "(42.2%)", "(31.6%)")
    has(SOL, "30.0\\,\\% in 2018, peaked at 56.0\\,\\% in 2020", "49.6\\,\\% in 2023, 39.4\\,\\% in 2024, "
        "42.2\\,\\% in 2025 and 31.6\\,\\%", "19 models labelled restricted use in 2023 and 14 in 2024")
    has(run("ex4_unrestricted.py"), "GPT-3 175B (davinci)   2020-05-28  Grok-1              41.2",
        "Jurassic-1-Jumbo       2021-08-11  Grok-1              26.8", "FLAN 137B              2021-09-03  "
        "Grok-1              26.0", "19.7 months", "16.2 months", "GPT-4 (Mar 2023)       2023-03-15  not yet matched")
    has(SOL, "from 23.1 to 41.2 months", "from 8.7 to 26.8")
    out = run("ex5_available.py")
    has(out, "ERNIE 3.0 Titan", "5 matched; median 17.7 months")
    assert out.count("not yet matched") == 5 and "AlphaStar" not in out and "Minerva" not in out
    has(SOL, "Five records are matched, with a median lag of 17.7 months")
    has(run("ex6_missing.py"), "2021: open  6 of  41 without estimate;  closed 11 of  38",
        "2023: open 15 of  59 without estimate;  closed 39 of  60", "closed 52 of  63",
        "2026: open 12 of  30 without estimate;  closed 60 of  65")
    has(SOL, "11 of 38 in 2021, 39 of 60 in 2023, 52 of 63 in 2025 and 60 of 65 in 2026", "6 of 41 and 12 of 30")
    has(run("ex7_top10.py"), "2026: 6 of 10 open; largest open model ranks 5",
        "2025: 1 of 10 open; largest open model ranks 9", "2024: 4 of 10 open; largest open model ranks 1")
    has(SOL, "6 of the ten largest estimates of 2026", "ranks fifth", "1 of ten, ranking ninth")
    has(run("ex8_lag_now.py"), "2020-01-01: open best 3.3e+22, closed reached it 2019-10-30, lag   2.1",
        "2022-01-01: open best 8.2e+22, closed reached it 2019-10-30, lag  26.1", "lag   9.9", "lag   9.6",
        "lag  12.9", "2026-11-13: open best 3.8e+25, closed reached it 2023-12-06, lag  35.2")
    has(SOL, "from 2.1 months in January 2020 to 26.1 in January 2022, fell to 9.9 in July 2022",
        "9.6 in January 2024 and 12.9 in January 2025", "to 35.2 months on 2026-11-13", "on 2023-12-06")


def test_problem():
    out = run("pb_release.py")
    has(out, "S1 support bot   B community   NO: more than 50M users; name must begin with Lark",
        "S1 support bot   C research    NO: commercial use", "S2 clinic triage B community   NO: banned use: "
        "medical diagnosis", "2 of 6 pairs allowed", "Lark-Helpdesk under B: allowed",
        "Four freedoms: A permissive yes, B community no, C research no", "R2 weights    A no  B no  C no",
        "R3 everything A yes  B no  C no", "A unrestricted, B restricted use, C non-commercial",
        "S1 support bot: month 9", "S2 clinic triage: month 9",
        "17. Lark-30B by 6PD: 2.7e+24; largest open estimate 3.8e+25, 14 times larger")
    has(SOL, "\\textbf{3.} 2 of 6.", "\\textbf{8.} R3 under A.", "A: unrestricted; B: restricted use; C: "
        "non-commercial", "Month 9, when the weights go out", "= 2.7\\times10^{24}$", "is 14 times larger")
