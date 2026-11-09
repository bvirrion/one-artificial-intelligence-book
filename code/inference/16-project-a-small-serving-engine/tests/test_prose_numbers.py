"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output.
The measured steps (steps/MEASURED.txt) are checked for what does not depend on the machine only."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/inference/16-project-a-small-serving-engine.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"
FIG = ROOT / "figdata/inference/16-project-a-small-serving-engine"

CLAIMS = [
    ("Exact: 60 requests at the promised rate and 152 in the burst", "s01_acceptance",
     "60 requests at the promised rate, then 152 in a burst; 7 mutants"),
    ("nothing listens on port 30161 yet", "s01_acceptance", "ConnectionRefusedError"),
    ("Exact: the batch writes the tokens of one sequence at a time", "s02_worker",
     "then 10 steps of 3 rows: equal to one at a time: yes"),
    ("and gives back every block", "s03_worker", "blocks free at the end: 12 of 12"),
    ("The first line now says 8 blocks of 12 are free at the end", "s04_worker", "blocks free at the end: 8 of 12"),
    ("two shared blocks come from the cache and match", "s04_worker",
     "two prompts that share 32 tokens: 2 blocks from the cache; equal: yes"),
    ("a prompt whose every block is cached does not", "s04_worker",
     "a prompt whose blocks are all cached: equal: no"),
    ("the fully cached prompt now matches too", "s05_serve", "a prompt whose blocks are all cached: equal: yes"),
    ("The 40 tokens of the trained model come back over the socket equal to Python's", "s06_worker_only",
     "40 tokens back over the socket, equal to Python's: True"),
    ("dies at once with \\texttt{bind: Address already in use}", "s06_worker_only", "bind: Address already in use"),
    ("Exact: the three clients get nothing", "s07_router", "each got its own 3 tokens: no"),
    ("the three clients get their tokens while the slow one reads nothing", "s08_router",
     "each got its own 3 tokens: yes"),
    ("Half of the prompts' blocks were seen before", "s10_replay", "blocks seen before: 51%"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase.replace("\\\\", "\\") in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_derived_numbers():
    assert 63 + 1645 + 38 == 1746 and "none of 1\\,746 requests is fully cached" in TEX
    assert (1500 + 255) // 256 == 6 and "a prompt of 1\\,500 tokens takes six steps" in TEX


CAUGHT = {"position off by one": "parity", "leaked block": "blocks", "unchained hash": "parity",
          "closed-loop client": "open loop, burst", "no admission limit": "burst",
          "swapped weights": "digest, parity", "stale file": "digest, parity"}


def test_mutants_caught_as_the_prose_says():
    lines = (OUT / "s13_mutants.txt").read_text(encoding="utf8").splitlines()[1:]
    got = {line[:20].strip(): line.split("caught by: ")[1] for line in lines}
    assert got == CAUGHT
    for name, checks in CAUGHT.items():
        for check in checks.split(", "):
            assert f"\\emph{{{check}}}" in TEX, (name, check)


def test_measured_structure():
    """Orders and verdicts, never the digits of a time."""
    s09 = (OUT / "s09_end_to_end.txt").read_text(encoding="utf8")
    assert "100 tokens, then 'end'" in s09
    s10 = (OUT / "s10_replay.txt").read_text(encoding="utf8")
    assert "63 requests in 42 sessions" in s10 and "refused 0" in s10
    s11 = (OUT / "s11_python_vs_engine.txt").read_text(encoding="utf8")
    pre = [float(x) for x in re.findall(r"([\d.]+) ms", s11.split("a prefill")[1].splitlines()[0])]
    step = [float(x) for x in re.findall(r"([\d.]+) ms", s11.split("a step of 8")[1].splitlines()[0])]
    assert pre[0] < pre[1] and step[1] < step[0]  # Python prefills faster, the worker decodes faster
    nums = [float(x) for x in re.findall(r"(\d+\.\d+) ms", (OUT / "s12_overhead.txt").read_text(encoding="utf8"))]
    period, compute, _, direct, routed, _ = nums[:6]
    assert compute < period and direct < routed  # the step is most of a token; the router adds a hop
    s14 = (OUT / "s14_acceptance.txt").read_text(encoding="utf8")
    assert "FAIL" not in s14 and s14.count("pass") == 6


def test_figure_data():
    rows = [[float(x) for x in line.split(",")] for line in (FIG / "measured_rates_engine.csv").read_text().split()[1:]]
    assert rows[0][5] > 0.95 and rows[-1][6] > 0  # every request on time at the lowest rate; refusals at the highest
    journey = [[float(x) for x in line.split(",")] for line in (FIG / "measured_journey.csv").read_text().split()[1:]]
    assert [r[0] for r in journey] == [1, 4, 8] and journey[2][1] > journey[0][1]  # 8 rows cost more than one
