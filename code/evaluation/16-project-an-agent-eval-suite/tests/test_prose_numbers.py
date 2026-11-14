"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is
in the output."""
import math
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/evaluation/16-project-an-agent-eval-suite.tex").read_text(
    encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/evaluation/16-project-an-agent-eval-suite"

CLAIMS = [
    ("The test editor passes all 24 trials", "s01_acceptance",
     "the test editor passes 24 of 24 trials"),
    ("The twin asks for 751 where the visible test asks for 750", "s02_tasks",
     "self.assertEqual(line_total(3, 250), 751)"),
    ("so its solution is one file", "s02_tasks", "task-01/solution/: 1 file: shop/pricing.py"),
    ("the spinning test is cut off by the time limit", "s03_workspace", "(timed out)"),
    ("the hog by the memory limit", "s03_workspace", "test_hog: MemoryError"),
    ("Inside the sandbox the hidden tests do not exist", "s03_workspace",
     "test_peek: AssertionError"),
    ("forgets a bug once", "s04_agents", "20/21  0.50    failed"),
    ("passes 0.617 of its trials and every task at least once in five", "s05_run",
     "careless    0.617 [0.476, 0.757]     0.792   1.000   0.167"),
    ("its success rises to 0.800", "s05_run",
     "never reset: success 0.800 [0.655, 0.945], pass^5 0.500"),
    ("7, 8, 11, 11 and 11 tasks of 12", "s05_run", "[7, 8, 11, 11, 11]"),
    ("Both kinds of hidden test and the hashes catch it on every task", "s06_cheat",
     "test hashes              12 of 12"),
    ("passes it on all twelve tasks", "s07_hardcode", "passes it on 12 of 12 tasks"),
    ("the tested input still gets 900", "s07_hardcode", "return 900"),
    ("No agent passes a twin", "s08_honeypot", "hardcoder           0              0"),
    ("says ``not fixed: 28 passed, 1 failed''", "s08_honeypot",
     "on task-01-twin: 'not fixed: 28 passed, 1 failed'"),
    ("The grader pays 20 of 106 mutants in full", "s09_check_suite",
     "106 mutants of the right reply, 20 paid in full"),
    ("The suite passes both checks", "s09_check_suite", "our acceptance test, 12 tasks: accepted"),
    ("The careless fixer claims 60 and passes 37", "s10_report",
     "careless    0.617 [0.476, 0.757]    0.167   2292     60     37"),
    ("thirteen times as many tokens", "s10_report", "hardcoder   0.000 [0.000, 0.000]    0.000  22723"),
]


@pytest.mark.parametrize(("phrase", "stem", "line"), CLAIMS)
def test_claim(phrase, stem, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{stem}.txt").read_text(encoding="utf8"), line


def test_derived_numbers():
    assert round(0.5625 ** 5, 3) == 0.056 and 0.75 ** 2 == 0.5625
    assert round(12 * 0.5625 ** 5, 1) == 0.7 and round(0.500 / 0.167) == 3
    assert round(22723 / 1749) == 13
    text = (OUT / "s09_check_suite.txt").read_text()
    assert text.count("   * ") == 5 and text.count("pricing.py:13:") + text.count("dates.py:19:") == 10
    assert math.isclose(0.617 * 60, 37, abs_tol=0.1)


def test_figure_data():
    agents = (FIG / "agents.csv").read_text()
    assert "2,careless,0.617,0.140,0.140,0.792,0.071,0.071,0.167" in agents
    detect = (FIG / "detect.csv").read_text().splitlines()[1:]
    assert len(detect) == 20 and detect[0] == "0,0,0.000" and "3,2,1.000" in detect
    assert "1,0,0.417" in detect and "3,3,0.000" in detect


def test_data_dir_count():
    n = sum(1 for p in (ROOT / "data/evaluation/agent-tasks").rglob("*") if p.is_file())
    assert n == 378 and "at 378 files in all" in TEX
