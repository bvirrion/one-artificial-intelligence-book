"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
RAW = (ROOT / "parts/distributed/16-kubernetes-for-training.tex").read_text(encoding="utf8")
TEX = " ".join(re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", RAW).split())
OUT = HERE / "outputs"

CLAIMS = [
    ("Six of six slots allocated, no work done", "s04_deadlock", "6 of 6 slots allocated"),
    ("Six of six slots allocated, no work done", "s04_deadlock", "job a: 3 of 4 pods running, 0 ticks done"),
    ("Each job holds three slots", "s04_deadlock", "job b: 3 of 4 pods running"),
    ("One job runs while the other waits whole", "s05_gang", "job b: started at tick 6"),
    ("Four ranks from four indices, and one fingerprint", "s06_indexed", "rank 3: step 200: loss 5.189, weights c881bd8d1239"),
    ("a resume from step 100", "s08_restart_all", "rank 0: starts at step 100"),
    ("The run ends on \\texttt{c881bd8d1239}", "s08_restart_all", "weights c881bd8d1239"),
    ("The controller deleted six pods", "s08_restart_all", "deleting the 6 pods"),
    ("rank 0 stopped at once, in the middle of a wait", "s08_restart_all", "rank 0: SIGTERM, stopping"),
    ("Exit code 137 three times, and the Job gives up", "s09_oom", "BackoffLimitExceeded (3 pods failed)"),
    ("50 steps of six pods are lost", "s10_priority", "resumed from step 200"),
    ("With 30, it does", "s10_priority", "resumed from step 250"),
    ("rank 0 was given a timeout", "s07_one_dies", "rank 0: peer lost: timed out"),
    ("The replacements wait for a rank 0 that no longer listens", "s07_one_dies", "on node3: Running, still waiting"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"


def test_four_oom_kills_are_three():
    text = (OUT / "s09_oom.txt").read_text(encoding="utf8")
    assert text.count("OOMKilled, exit code 137") == 3


def test_a_minute_per_eightfold():
    text = (OUT / "s11_startup.txt").read_text(encoding="utf8")
    medians = [int(m) for m in re.findall(r"^\s+\d+\s+(\d+)s", text, re.M)]
    steps = [b - a for a, b in zip(medians, medians[1:], strict=False)]
    assert len(medians) == 5 and all(35 <= s <= 65 for s in steps)
    assert "Each eightfold growth of the gang adds about a minute to the median start" in TEX


def test_preempted_at_250_lost_50():
    text = (OUT / "s10_priority.txt").read_text(encoding="utf8")
    assert text.count(" 250  job/urgent             created") == 2 and "grace period 5 s" in text


def test_simulator_size():
    lines = len((ROOT / "code/lab/kubesim.py").read_text().splitlines())
    assert 350 <= lines <= 450 and "a simulator of some 400 lines" in TEX
