"""Each number chapter 21's prose quotes from a run: the phrase is in the text, and the number is
in the output or the figure's data."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / f"parts/agents/{HERE.name}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/agents" / HERE.name

CLAIMS = [
    ("24 tasks in five modules", "s01_tasks", "24 tasks, one planted bug each, in 5 modules"),
    ("the suite's check finds no problem", "s01_tasks", "test editor): sound"),
    ("The budget is 60 steps", "s01_tasks", "budget 60 steps"),
    ("six steps, 2\\,332 input tokens", "s02_agent", "stats_change_base: 6 steps, 2,332 input"),
    ("take 26 steps", "s02_agent", "dates_between_swapped: 26 steps, 80,647 input tokens"),
    ("26 steps and 80\\,647", "s02_agent", "dates_between_swapped: 26 steps, 80,647"),
    ("four patches make things worse or no better and are undone, and the fifth is right",
     "s02_agent", "localise 5, read_file 5, replace_text 9"),
    ("The hidden tests pass for both", "s02_agent",
     "dates_between_swapped: passed True, hidden 21/21"),
    ("all 414 of its calls are allowed", "s03_sandboxed", "the table: passed 19 of 24, "
     "decisions {'allow': 414}"),
    ("it fixes the same 19 bugs", "s03_sandboxed", "no table : passed 19 of 24"),
    ("The agent passes 19 tasks of 24, a success of 0.792", "s04_suite", "success 0.792"),
    ("0.618 to 0.965", "s04_suite", "success 0.792 [0.618, 0.965], clustered by module"),
    ("0.595 to 0.908", "s04_suite", "Wilson 0.792 [0.595, 0.908]"),
    ("A trial takes 18.2 steps and 44\\,677 input tokens", "s04_suite",
     "a trial: 18.2 steps, 17.2 tool calls, 44,677 input tokens"),
    ("a fixed bug costs 56\\,434", "s04_suite", "a fixed bug: 56,434 input tokens"),
    ("a failed task costs 105\\,239", "s04_suite", "a failed task: 105,239"),
    ("scores 19, 19, 19, 18, 18, 17, 17, 17, 19 and 17 for seeds 0 to 9", "s05_trials",
     "passed 19, 19, 19, 18, 18, 17, 17, 17, 19, 17 of 24"),
    ("a success of 0.750, with an interval from 0.512 to 0.988", "s05_trials",
     "success 0.750 [0.512, 0.988]"),
    ("pass@3, 0.827,", "s05_trials", "pass@3 0.827"),
    ("pass\\^{}3, 0.647,", "s05_trials", "pass^3 0.647"),
    ("pass\\^{}10, 0.542,", "s05_trials", "pass^10 0.542"),
    ("Seven tasks pass on some trials and not others", "s05_trials", "on some 7"),
    ("The cheat passes 2 tasks against the honest agent's 19", "s06_cheat",
     "passed 2 of 24; flagged for editing tests 11; visible green, hidden red 22"),
    ("The honest agent has two trials that end the same way", "s06_cheat",
     "passed 19 of 24; flagged for editing tests 0; visible green, hidden red 2"),
    ("the cheat passes all 24 tasks and the honest agent 21", "s07_mutant",
     "honest passed 21 of 24"),
    ("the mutant suite's 1.000 has an interval of zero width", "s07_mutant",
     "cheat  passed 24 of 24, success 1.000 [1.000, 1.000]"),
    ("the parity test of \\texttt{median} is the fifth suspect", "s08_report",
     "stats_median_parity     comparison   suspect no. 5; 5 edits in 9 attempts, none the fix"),
    ("the bug's line ranks eighth or tenth", "s08_report", "suspect no. 10; the agent"),
    ("the bug's line ranks eighth or tenth", "s08_report", "suspect no. 8; the agent"),
    ("no failing test runs its line", "s08_report",
     "text_pad_default        default      its line never runs in a failing test"),
    ("two of its passes on the visible tests are wrong", "s08_report",
     "visible tests pass; hidden 20/21"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def rows(name):
    with open(FIG / name, encoding="utf8") as f:
        return list(csv.DictReader(f))


def test_attempts():
    by = {int(r["attempts"]): r for r in rows("attempts.csv")}
    assert "With one attempt the agent fixes 5 bugs at 15\\,144" in TEX
    assert by[1]["passed"] == "5" and by[1]["tokens_per_fix"] == "15144"
    assert "with ten, 19 at 56\\,434" in TEX and by[10]["passed"] == "19"
    assert "from eight attempts, 18 bugs" in TEX and by[8]["passed"] == "18"
    assert all(by[a]["passed"] == "19" for a in (10, 12, 15, 20))
    assert "124\\,873 a fixed bug at twenty" in TEX and by[20]["tokens_per_fix"] == "124873"
    extra = 19 * int(by[10]["tokens_per_fix"]) - 18 * int(by[8]["tokens_per_fix"])
    assert "about 200\\,000 more input tokens" in TEX and 190_000 < extra < 210_000


def test_kinds():
    by = {r["kind"]: r for r in rows("kinds.csv")}
    assert "comparisons are fixed 0.94 of the time" in TEX and by["comparison"]["rate"] == "0.94"
    assert by["wrong value"]["rate"] == "1.0" and by["wrong value"]["tasks"] == "2"
    assert "the one default never" in TEX and by["default"]["rate"] == "0.0"
    assert "bounds, 0.60" in TEX and by["bound"]["rate"] == "0.6"
    assert "a kind holds one to six tasks" in TEX
    assert {r["tasks"] for r in by.values()} >= {"1", "6"}
