"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output.
The measured step (s02) is checked for what does not depend on the machine only."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/inference/20-long-sessions-and-tool-loops.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"
FIG = ROOT / "figdata/inference/20-long-sessions-and-tool-loops"

CLAIMS = [
    ("An agent turn sends 254 input tokens for each output token, against 6 for chat", "s01_traffic", "254:1"),
    ("94.8\\,\\% of its input was already sent", "s01_traffic", "94.8%"),
    ("except the 3.7\\,\\% that wait", "s01_traffic", "   3.7%"),
    ("measures 5\\,495 input tokens a turn", "s03_quadratic", "mean prompt 5,495"),
    ("219\\,787 tokens", "s03_quadratic", "219,787"),
    ("prefilled 844\\,404 on average, 3.8 times as many", "s03_quadratic", "844,404"),
    ("gives 794\\,563", "s03_quadratic", "794,563"),
    ("35\\,540 tokens of prefill, 24 times fewer", "s03_quadratic", "35,540 (24x fewer)"),
    ("At turn 96 a hit costs 6\\,925 uncached tokens and a miss 77\\,765", "s04_turn_gap", "6,925   a miss would cost  77,765"),
    ("The cache serves 96.2\\,\\% of turns", "s05_slow_tool", "cache hits: 96.2% of turns"),
    ("of which only 62.9\\,\\% hit", "s05_slow_tool", "62.9% hits"),
    ("A fifth of the bill goes to them; with no miss the bill would be 1.22 times smaller", "s05_slow_tool",
     "1.22 times"),
    ("not on the 690 turns that would have missed", "s06_keep_warm", "18.7%      690"),
    ("12\\,800 uncached tokens", "s07_compaction", "adds 12,800 and saves 2,700"),
    ("it pays after 4.7 turns", "s07_compaction", "after 4.7 turns"),
    ("With 46 cold resumes in ten minutes", "s09_scheduling", "46 of them cold resumes"),
    ("1.66 seconds after the previous one", "s09_scheduling", "79  1660"),
    ("Chunks of 512 bound every gap at 38\\,ms", "s09_scheduling", "34    38"),
    ("finds 73.5\\,\\% of chat's prompt tokens and only 47.5\\,\\% of the agents'", "s10_fleet", "73.5%    47.5%"),
    ("for 86\\,\\%", "s10_fleet", "86.2%"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_measured_structure():
    """Counts and verdicts, never the digits of a time."""
    rows = [line.split() for line in (OUT / "s02_engine_loop.txt").read_text(encoding="utf8").splitlines()[2:]]
    assert rows[-1][-1] == "error" and rows[-1][1] == "2142" and "Turn 12's prompt of 2\\,142 tokens" in TEX
    cached, salted = [float(r[2]) for r in rows[1:-1]], [float(r[3]) for r in rows[1:-1]]
    assert all(s > c for s, c in zip(salted[3:], cached[3:], strict=True)) and salted[-1] > 3 * cached[-1]


def test_figure_data():
    cost = list(csv.DictReader((FIG / "session_cost.csv").open()))
    assert len(cost) == 40 and float(cost[-1]["none"]) == pytest.approx(829.3)
    assert float(cost[-1]["miss"]) > float(cost[-1]["cache"]) and cost[19]["miss"] == cost[19]["cache"]
    pause = list(csv.DictReader((FIG / "pause.csv").open()))
    assert {r["pay"] for r in pause} == {"0.10", "1.25"} and pause[-1]["hour"] == "2.00"
    lengths = list(csv.DictReader((FIG / "lengths.csv").open()))
    assert all(int(r["agent_in"]) > int(r["chat_in"]) and int(r["agent_out"]) < int(r["chat_out"]) for r in lengths)


def test_derived_numbers():
    assert 3000 + 40 * 865 == 37_600 and "about 37\\,000 tokens of input" in TEX
    assert round(844_404 / 219_787, 1) == 3.8 and round(8596 / 182) == 47
    assert round((1.25 - 0.1) / 0.1, 1) == 11.5 and round(11.5 * 270 / 60) == 52
    assert 64_972 - 3000 == 61_972 and "writes 62\\,000 tokens" in TEX
    assert 1_000_000 * 2**19 / 2**30 == pytest.approx(488.3, abs=0.1)
