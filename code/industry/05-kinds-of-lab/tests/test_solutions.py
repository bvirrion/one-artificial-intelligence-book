"""Every number in chapter 5's solutions, checked against the exercise scripts' output. All read hand-typed tables,
the derived Epoch AI table, or invented data, so all are exact everywhere."""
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
    out = run("ex1_leaders.py")
    assert out.count("<- differs") == 4 and "lab Google DeepMind     11" in out and "plain Facebook AI" in out
    has(SOL, "They disagree in 4 of the 8 years", "first with 6", "tie at 11")
    has(run("ex2_names.py"), "Google DeepMind       51 rows  2015-09-09", "DeepMind              42 rows  2015-10-01 to 2024-05-20",
        "to 2023-04-14", "Facebook              12 rows  2016-11-16 to 2023-12-08")
    has(SOL, "rows from 2015-09-09", "runs to 2024-05-20", "runs to 2023-04-14", "to 2023-12-08")
    has(run("ex3_collab.py"), "(15.2%)", "( 6.4%)", "( 2.1%)", "(50.0%)", "(36.3%)")
    has(SOL, "15.2\\,\\% in 2024, 6.4\\,\\% in 2025 and 2.1\\,\\% in 2026")
    has(run("ex4_credit.py"), "full  16   fractional  13.7", "full  12   fractional   8.9", "full   8   fractional   2.7",
        "full   7   fractional   7.0", "total credit: full 228, fractional 119, rows 119")
    has(SOL, "from 16 to 13.7", "from 12 to 8.9", "from 8 to 2.7", "228 credits for 119 models")
    has(run("ex5_frontier.py"), "52 of  59", "20 of  23", "36 of  47", " 1 of  10")
    has(SOL, "52 of OpenAI's 59", "Anthropic's 20 of 23", "Google DeepMind's 36 of 47", "1 of 10 for DeepSeek")
    has(run("ex6_country.py"), "2024 rows now: 99", "US 58 (AI Index 40), China 31 (AI Index 15), Europe 8 (AI Index 3)")
    has(SOL, "58 with a US-based", "31 with a Chinese one", "8 with a European one")
    has(run("ex7_open.py"), "industry 20/46", "industry 13/50", "industry 25/69", "industry 27/82", "industry 38/100",
        "industry 29/93")
    has(SOL, "20 of 46 in 2021, 13 of 50 in 2022, 25 of 69 in 2023, 27 of 82 in 2024, 38 of 100 in 2025 and 29 of 93")
    has(run("ex8_concentration.py"), "top five 32.2%, HHI 0.033", "top five 53.7%, HHI 0.082", "top five 52.1%",
        "top five 40.6%", "top five 53.4%", "top five 39.6%")
    has(SOL, "32.2\\,\\% of 2023's models (Herfindahl index 0.033) and 53.7\\,\\% of 2025's (0.082)", "52.1\\,\\%")


def test_problem():
    out = run("pb_classify.py")
    has(out, "14 models, 7 names", "rows whose organisation changes under the alias table: 5",
        "[('Cobalt Systems', 4), ('University of Eastgate', 3)]", "[('Cobalt Systems', 6), ('Harbor Labs', 3)]",
        "Harbor-1 is nonprofit institute, Harbor-2 is frontier lab",
        "plain: {'academia': 3, 'big-tech lab': 4, 'frontier lab': 1, 'startup': 2, 'unclassified': 5}",
        "dated: {'academia': 3, 'big-tech lab': 6, 'frontier lab': 2, 'nonprofit institute': 1, 'startup': 3}",
        "today: {'academia': 3, 'big-tech lab': 6, 'frontier lab': 3, 'startup': 3}",
        "['Cobalt-XL', 'Harbor-2', 'BF-5', 'Cobalt-L', 'NW-3']",
        "top five, plain: {'big-tech lab': 3, 'startup': 1, 'unclassified': 1}",
        "top five, dated: {'big-tech lab': 3, 'frontier lab': 1, 'startup': 1}",
        "industry alone 10/14, with collaborations 11/14")
    has(SOL, "Seven names", "Five rows", "4 rows by plain name, 6 after", "unclassified 5 (15 credits",
        "60, 20 and 20\\,\\%", "Industry alone 10 of 14; with collaborations 11 of 14")
