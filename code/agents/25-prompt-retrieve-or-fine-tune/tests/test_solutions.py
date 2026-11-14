"""Every number in chapter 25's solutions: each exercise script runs, and its output holds the
numbers the solution quotes. The scripts load READER and fine-tuned models from the cache, and
train any that are missing, minutes each: all are `reference` but ex3, which counts tokens."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
EXERCISES = HERE / "exercises"
SOL = " ".join((ROOT / f"parts/agents/solutions/{HERE.name}.tex").read_text(encoding="utf8")
               .split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)

CASES = {
    "ex4_reworded.py": (
        ["reworded in training 0.0: as asked 1.000, reworded 0.003",
         "reworded in training 0.5: as asked 0.960, reworded 0.988"],
        ["TUNED gets 0.960 of the questions as asked right and 0.988 of the reworded ones, "
         "against 1.000 and 0.003"]),
    "ex1_share.py": (
        ["0.05 changed: TUNED 0.950, last month's index 0.950, re-indexed 1.000",
         "0.10 changed: TUNED 0.900, last month's index 0.900, re-indexed 1.000",
         "0.30 changed: TUNED 0.700, last month's index 0.700, re-indexed 1.000"],
        ["each get 0.950 right, and READER re-indexed 1.000; with a tenth, 0.900; with three "
         "tenths, 0.700"]),
    "ex2_chunks.py": (
        ["a fact a chunk, k=1: found 1.000, right 1.000,  24.0 tokens",
         "a fact a chunk, k=2: found 1.000, right 1.000,  34.2 tokens",
         "a town a chunk, k=1: found 1.000, right 0.043,  51.8 tokens",
         "a town a chunk, k=2: found 1.000, right 0.048,  81.0 tokens"],
        ["READER gets 0.043 and 0.048 right, against 1.000 with one fact a chunk, and reads "
         "51.8 and 81.0 tokens a question against 24.0 and 34.2"]),
    "ex3_size.py": (
        ["   400 facts: prompt     4,513, retrieve  34.2, fine-tune  12.8",
         " 4,000 facts: prompt    45,013, retrieve  33.2, fine-tune  12.8",
         "40,000 facts: prompt   450,013, retrieve  33.2, fine-tune  12.8"],
        ["4\\,513 tokens a question at 400 facts, 45\\,013 at 4\\,000 and 450\\,013 at "
         "40\\,000; with two retrieved passages, 34.2, 33.2 and 33.2; fine-tuned, 12.8"]),
    "ex5_patch.py": (
        ["retrained changed: 1.000 right", "retrained same   : 1.000 right",
         "retrained tokens trained: 1,949,575", "patched   changed: 1.000 right",
         "patched   same   : 0.192 right", "patched   tokens trained: 194,979"],
        ["1.000 right, and answers only 0.192 of the 360 others right",
         "it trained on 194\\,979 tokens, a tenth of the retrain's 1\\,949\\,575"]),
    "ex6_margin.py": (
        ["before m=1.0: right 1.000, retrieved 0.250, 18.0 tokens",
         "before m=2.0: right 1.000, retrieved 0.255, 18.1 tokens",
         "before m=4.0: right 1.000, retrieved 0.350, 20.1 tokens",
         "after  m=0.0: right 0.900, retrieved 0.000, 12.8 tokens",
         "after  m=1.0: right 0.927", "after  m=2.0: right 0.927",
         "after  m=4.0: right 0.940", "after  m=inf: right 1.000, retrieved 1.000, 34.2"],
        ["0.250, 0.255 and 0.350 of the questions at $m = 1$, 2 and 4, for 18.0, 18.1 and 20.1",
         "0.900 right with no retrieval, 0.927 at $m = 1$ and 2, 0.940 at $m = 4$, and 1.000"]),
    "ex7_steps.py": (
        [" 500 steps: right 0.168, 1,461,090 token passes",
         "1000 steps: right 0.738, 2,930,925 token passes",
         "2000 steps: right 1.000, 5,848,725 token passes"],
        ["0.168 right after 500 steps, 0.738 after 1\\,000 and 1.000 after 2\\,000, for "
         "1\\,461\\,090, 2\\,930\\,925 and 5\\,848\\,725 tokens"]),
    "ex8_read.py": (
        ["reading practice 0.3: no passage 1.000, reading 1.000, shown today's: today's 40,"
         " last month's 0 of 40", "reading practice 0.0: no passage 1.000, reading 0.000, "
         "shown today's: today's 8, last month's 0 of 40"],
        ["1.000 right with no passage", "0.000 of the 200 new towns right",
         "today's value on 8 of the 40 changed facts, last month's on none"]),
    "pb_weekly.py": (
        ["tokens a question: retrieve 34.2, fine-tune 12.8; a retrain 5,848,725, a patch 584,937",
         "retrieval cheaper above 0.037 retrains", "retrieval cheaper above 0.368 retrains",
         "retrieval cheaper above 3.676 retrains", "one retrain a week pays: 272,034",
         "fine-tune, 0.25 retrains a week         2,737,181",
         "fine-tune,    1 retrains a week         7,123,725",
         "fine-tune,    1 retrains a week        18,598,725",
         "retrieve             34,250,000", "every 2 weeks: 0.950", "every 4 weeks: 0.860",
         "every 8 weeks: 0.712"],
        ["a retrain is 5\\,848\\,725 tokens", "the patch 584\\,937",
         "0.037, 0.368 and 3.676 retrains a week", "272\\,034 questions a week",
         "1.000, 0.950, 0.860 and 0.712", "2\\,737\\,181 tokens a week against 3\\,425\\,000",
         "7\\,123\\,725 tokens a week", "18\\,598\\,725 tokens against 34\\,250\\,000"]),
}
FAST = {"ex3_size.py"}


@pytest.mark.parametrize("script", [pytest.param(s, marks=() if s in FAST
                                                 else pytest.mark.reference) for s in sorted(CASES)])
def test_solution(script):
    out = subprocess.run([sys.executable, str(EXERCISES / script)], capture_output=True,
                         text=True, cwd=EXERCISES, check=True, timeout=1800).stdout
    lines, phrases = CASES[script]
    for line in lines:
        assert line in out, line
    for p in phrases:
        assert p in SOL, p
