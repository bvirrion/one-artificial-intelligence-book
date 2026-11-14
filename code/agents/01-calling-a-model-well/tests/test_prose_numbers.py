"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output.
The measured step (s12) is checked for its structure and ratios only."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/agents/01-calling-a-model-well.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/agents/01-calling-a-model-well"

CLAIMS = [
    ("The reply is \\texttt{[9]}", "s01_first_call", "'[9]'"),
    ("the request cost 30 input tokens", "s01_first_call", "input_tokens=30, output_tokens=4"),
    ("At temperature 0 the six replies are the same, \\texttt{tokens}", "s02_temperature",
     "temperature 0.0: ['tokens', 'tokens', 'tokens', 'tokens', 'tokens', 'tokens']"),
    ("and one is \\texttt{towers}", "s02_temperature", "'towers'"),
    ("gets \\texttt{topolrowers} again", "s02_temperature", "seed 3 again at temperature 1.0: 'topolrowers'"),
    ("all 300 replies end on their own and 258 are right", "s03_max_tokens", "right 258/300, {'end': 300}"),
    ("At 3, 136 replies are cut, and the score falls to 185", "s03_max_tokens",
     "right 185/300, {'max_tokens': 136"),
    ("with \\texttt{volum} for \\texttt{volumes}", "s03_max_tokens", "-> 'volum'"),
    ("the text is \\texttt{river}, without the period", "s04_stop", "text 'river'    stop reason stop"),
    ("With \\texttt{e} the answer becomes \\texttt{riv}", "s04_stop", "text 'riv'"),
    ("The output tokens are 5 in all three rows", "s04_stop", "output tokens 5"),
    ("The count before sending is exact, 4\\,362 input tokens", "s05_count", "usage: 4362 input"),
    ("0.067086 at most against 0.028701 spent", "s05_count", "cost 0.028701; at most 0.067086"),
    ("the job ended with six answers of a thousand", "s06_faulty", "6 answers of 1000"),
    ("The seventh request met a server error", "s06_faulty", "APIError: 500 server error"),
    ("the server refused 1\\,449\\,705 attempts", "s07_retry_now", "refused 1449705"),
    ("The last answer comes at 440\\,s", "s07_retry_now", "last answer 440 s"),
    ("2\\,023 refusals with 3 retries, 4\\,609 with 10", "s08_backoff", "refused 2023"),
    ("378 requests are lost with 3 retries, 343 with 10", "s08_backoff", "lost 343, refused 4609"),
    ("the 622 answered with 3 retries", "s08_backoff", "answered 622, lost 378"),
    ("costs 26 seconds, 6\\,\\%", "s09_pace", "paced at 114/min: answered 1000, lost 0, refused 0, last answer 466 s"),
    ("ends at 440\\,s, the same time as the storm", "s09_pace", "paced at 120/min: answered 1000, lost 0"),
    ("The loop spent 143 seconds of backoff and 20 attempts", "s10_not_retryable", "20 attempts in 143 s"),
    ("sends a prompt of 364 tokens to a model whose window is 128", "s10_not_retryable", "prompt of 364 tokens"),
    ("with 30\\,s and 3 retries, the longest request takes 92\\,s, and with 5\\,s, 17\\,s", "s11_deadline",
     "max    92.4 s"),
    ("Two requests of 300 now fail", "s11_deadline", "deadline 12   : failed   2"),
    ("the longest takes 16\\,s, more than the deadline", "s11_deadline", "max    16.0 s"),
    ("one in a hundred takes two hours or more", "s11_deadline", "p99  7201.3 s, max 10802.4 s"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase.replace("\\\\", "\\") in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_derived_numbers():
    assert (1000 - 120) / 2 == 440 and round(1449705 / 1000) == 1450 and "1\\,450 for each answer" in TEX
    assert 120 + 2 * 250 == 620 and "120 plus 2 a second, 620 in those 250 seconds" in TEX
    assert round(0.052371 / 0.028701 - 1, 2) == 0.82 and (9162 - 4362) / 300 == 16
    assert "16 more input tokens on every one of the 300 requests, 4\\,800 in all" in TEX
    assert round(466 / 440 - 1, 2) == 0.06 and round(125 / 120 - 1, 3) == 0.042
    assert round(0.03 + 0.005 + 0.002, 3) == 0.037 and "3.7\\,\\% of calls fail, 37 in a thousand" in TEX


def test_faults_in_the_seed():
    import random
    fails = sum(random.Random(f"6:{n}").random() < 0.037 for n in range(1000))
    assert fails == 45 and "45 in this seed's first thousand draws" in TEX


def test_measured_structure():
    rows = [re.findall(r"[\d.]+", line) for line in (OUT / "s12_batch.txt").read_text().splitlines()[1:]]
    rate = {int(r[0]): float(r[3]) for r in rows}
    model = {int(r[0]): float(r[4]) for r in rows}
    assert sorted(rate) == [1, 2, 4, 8]
    assert 1.6 < rate[2] / rate[1] < 2.1 and rate[4] / rate[1] > 3.0  # "nearly double", "more than triple"
    assert model[8] > 2 * model[1]  # the model's time per call grows on one shared core


def test_figure_data():
    rows = list(csv.DictReader((FIG / "refusals.csv").open()))
    now = [int(r["retry_now"]) for r in rows]
    back = [int(r["backoff"]) for r in rows]
    assert sum(now) == 1449705 and sum(back) == 2023
    peak = max(range(len(now)), key=now.__getitem__)
    assert now[peak] > 74000 and 240 <= int(rows[peak]["t"]) <= 260
    assert all(80 <= b <= 120 for b, r in zip(back, rows, strict=True) if 60 <= int(r["t"]) <= 250)
    assert all(b == 0 for b, r in zip(back, rows, strict=True) if int(r["t"]) > 260)
