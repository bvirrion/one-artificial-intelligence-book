"""Each number chapter 23's prose quotes from a run: the phrase is in the text, and the number is
in the output or the figure's data; the numbers the prose derives are recomputed."""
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
    ("The bill is \\$103.19 a million requests", "s01_bill", "the bill: $103.19 a million"),
    ("769 of the 3\\,000 requests and 0.348 of the bill", "s01_bill",
     "last_word          769       22.3         4.9         0.348"),
    ("their prompts are the longest, 22.3 tokens", "s01_bill", "last_word          769       22.3"),
    ("still 0.470 of the bill", "s01_bill", "input tokens are 0.470 of the bill"),
    ("only 1\\,184 distinct ones", "s01_bill", "3000 requests, 1184 distinct"),
    ("ASSISTANT-S gets 0.283 right against 0.522, for \\$8.75", "s02_two_models",
     "ASSISTANT-S: right 0.283, $  8.75"),
    ("0.704 against 0.730 and 0.696 against 0.772", "s02_two_models",
     "first_letter  0.704 / 0.730"),
    ("0.696 against 0.772", "s02_two_models", "compare       0.696 / 0.772"),
    ("0.022, 0.026 and 0.054", "s02_two_models", "plural        0.022 / 0.371"),
    ("0.022, 0.026 and 0.054", "s02_two_models", "last_word     0.026 / 0.298"),
    ("0.022, 0.026 and 0.054", "s02_two_models", "echo          0.054 / 0.373"),
    ("drops accuracy from 0.522 to 0.402", "s03_cascade",
     "first-token margin >= 0.9: right 0.402, $69.39, deferred 0.605"),
    ("keeps 0.309, loses 2.6 points", "s03_cascade",
     "reply log-probability >= -1.0: right 0.496, $89.30, deferred 0.691"),
    ("keeps ASSISTANT's accuracy, 0.522, for \\$98.51", "s04_threshold",
     "0.99 / -0.25       0.497      105.71   |            0.522       98.51"),
    ("at $-0.5$ it gives up half a point", "s04_threshold",
     "0.95 /  -0.5       0.438       85.15   |            0.517       94.93"),
    ("The margin rule settles at 0.95 and gets 0.711 of easy traffic right", "s04_threshold",
     "margin tuned on easy traffic: 0.95; easy right 0.711"),
    ("gets 0.216 right against ASSISTANT's 0.348", "s04_threshold",
     "right 0.216 against ASSISTANT's 0.348, deferred 0.674"),
    ("it defers 0.998 of the requests and gets ASSISTANT's 0.348", "s04_threshold",
     "right 0.348 against ASSISTANT's 0.348, deferred 0.998"),
    ("The log-probability rule settles at $-0.5$", "s04_threshold",
     "logprob tuned on easy traffic: -0.5"),
    ("the bill falls to \\$43.79, 58\\,\\% less, because 0.605", "s05_exact_cache",
     "right 0.522, $43.79; hit rate 0.605; wrong hits 0"),
    ("\\texttt{Larger: 9 or 0}, comes 126 times", "s05_exact_cache",
     "'Larger: 9 or 0', comes 126 times"),
    ("hits 0.658 of the requests against the exact cache's 0.605, and the bill falls to \\$38.06",
     "s06_semantic", "right 0.512, $38.06 a million requests; hit rate 0.658"),
    ("52 hits answer a request", "s06_semantic", "52 hits wrong where ASSISTANT"),
    ("32 of them about last words", "s06_semantic", "last_word 32,"),
    ("\\texttt{Last word: cycles tsunami front} gets the answer to \\texttt{Last word: front "
     "tsunami cycles}, which is \\texttt{cycles}", "s06_semantic",
     "answered with the answer to 'Last word: front tsunami cycles': 'cycles'"),
    ("At 0.8 the cache hits 0.702 and is wrong 109 times", "s07_threshold_cache",
     "cosine >= 0.8       0.702   0.511         33.54          109"),
    ("at 0.6 the bill is \\$13.52 and only 0.356", "s07_threshold_cache",
     "cosine >= 0.6       0.882   0.356         13.52"),
    ("right on 0.132", "s07_threshold_cache", "cosine >= 0.5       0.976   0.132"),
    ("every pair that close is at exactly 1", "s07_threshold_cache",
     "cosine >= 1.0       0.658   0.512         38.06           52"),
    ("16 input tokens at step 1, 4\\,768 at step 100 and 9\\,568 at step 200", "s08_runaway",
     "16, 4768, 9568"),
    ("4\\,823 times as much", "s08_runaway", "$2.908200, 4823 times the first"),
    ("0.828 of a day's \\$35.11", "s08_runaway", "$35.1060; 0.828 of it on the 10 loops"),
    ("from \\$285.598 to \\$6.197", "s09_limits", "no limit              : $285.598"),
    ("from \\$285.598 to \\$6.197", "s09_limits", "$  6.197; stops {'answer': 1900, 'token"),
    ("the outage spends it in 31 tasks, and the next 1\\,169 are refused", "s09_limits",
     "$  2.027; stops {'answer': 800, 'token_budget': 31}; refused 1169"),
    ("The exact cache with ASSISTANT costs \\$43.79", "s10_total",
     "exact cache + ASSISTANT            43.79   0.522          0.0"),
    ("for 5.0 errors more a thousand", "s10_total",
     "cascade, log-prob >= -0.5          94.93   0.517          5.0"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def rows(name):
    with open(FIG / name, encoding="utf8") as f:
        return list(csv.DictReader(f))


def test_figures():
    lp = {r["threshold"]: r for r in rows("logprob.csv")}
    assert (lp["-0.5"]["cost"], lp["-1"]["right"]) == ("94.93", "0.496")
    assert [r["cost"] for r in rows("models.csv")] == ["8.75", "103.19"]
    cache = {r["threshold"]: r for r in rows("cache.csv")}
    assert cache["0.9"]["hit"] == cache["1.0"]["hit"] == "0.658"
    assert cache["0.9"]["wrong"] == "17.33" and cache["0.8"]["hit"] == "0.7023"


def test_derived():
    assert round(769 / 3000, 2) == 0.26  # "a quarter of the requests"
    assert round(15.3 / 2.1, 1) == 7.3 and round(12.9 / 5.1, 1) == 2.5  # 2.5 to 7 times
    assert round(1 - 0.605, 3) == 0.395 and round(1 - 0.691, 3) == 0.309  # kept by the small
    assert round(1 - 69.39 / 103.19, 2) == 0.33 and round(1 - 89.30 / 103.19, 2) == 0.13
    assert round(0.522 - 0.496, 3) == 0.026
    assert round(1 - 98.51 / 103.19, 3) == 0.045 and round(1 - 94.93 / 103.19, 2) == 0.08
    assert round(1 - 0.674, 3) == 0.326  # hard traffic kept by the margin rule
    assert round(1 - 43.79 / 103.19, 2) == 0.58 and round(43.79 / 103.19, 3) == 0.424
    assert round(2.9082 / 0.000603) == 4823
    assert 2000 - 800 - 31 == 1169 and 2000 - 900 == 1100  # refused, after the outage
    assert round(0.05 / 0.000603) == 83  # "about 80 times"
    assert round(103.19 - 94.93, 2) == 8.26 and round(43.79 - 43.28, 2) == 0.51
    assert round(43.28 - 37.62, 2) == 5.66 and round(15.3 - 5.0, 1) == 10.3
    assert round(43.28 - 32.64, 2) == 10.64 and round(18.0 - 5.0, 1) == 13.0
    assert round(5.66 / 10_300, 5) == 0.00055 and round(8.26 / 5_000, 4) == 0.0017
