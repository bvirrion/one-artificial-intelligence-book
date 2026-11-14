"""Each number chapter 13's prose quotes from a run: the phrase is in the text, and the number is
in the output. Numbers the prose derives are recomputed; the figure data is checked against the
outputs."""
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
    ("the second, given 1125, is the answer 1125", "s01_toolmodel",
     "toolmodel-small: stop 'end', text '1125'"),
    ("a call to \\texttt{calc} with 964, \\texttt{+} and 161", "s01_toolmodel",
     "args={'a': 964, 'op': '+', 'b': 161}"),
    ("36 tokens against 16", "s01_toolmodel", "tokens in 16 + 36"),
    ("Ten calls answer the question", "s03_standin", "answer; 10 calls"),
    ("Kormor's founding is on the third page of its record, and so is Orlun's", "s03_standin",
     "[record 7, page 3 of 4] Kormor was founded in 1363"),
    ("Kormor's founding is on the third page of its record, and so is Orlun's", "s03_standin",
     "[record 31, page 3 of 4] The river Ashbar runs through Orlun. Orlun was foun"),
    ("the last prompt grows from 617 tokens at 10 steps to 9\\,442 at 200", "s04_forever",
     "cap 200: cap, 200 calls, last prompt  9,442 tokens"),
    ("the last prompt grows from 617 tokens at 10 steps", "s04_forever",
     "cap  10: cap,  10 calls, last prompt    617 tokens"),
    ("searching Kormor and reading record~7, in turn", "s04_forever",
     "read 7 | search Kormor | read 7 | search Kormor"),
    ("The answered run takes 11 steps, the ten calls and the answer, and 3\\,497 input tokens.",
     "s05_stop", "answer     11         3,497  Orlun"),
    ("stopped at 20 steps for 11\\,141 tokens by the step budget", "s05_stop",
     "max_steps     20        11,141  None"),
    ("and at 7 steps by a token budget of 1\\,500", "s05_stop",
     "never done, max_tokens 1500                token_budget      7         1,345"),
    ("the step budget of 100 and 244\\,621 tokens", "s05_stop",
     "max_steps    100       244,621  None"),
    ("Stopped after two identical steps, it answers 30.", "s06_no_progress",
     "no_progress 2     right  30 of 200  stops {'no_progress': 170, 'answer': 30}"),
    ("At 3 the rule still stops 110 runs, at 4 it stops 30.", "s06_no_progress",
     "no_progress 3     right  90 of 200  stops {'no_progress': 110, 'answer': 90}"),
    ("At 3 the rule still stops 110 runs, at 4 it stops 30.", "s06_no_progress",
     "no_progress 4     right 170 of 200  stops {'answer': 170, 'no_progress': 30}"),
    ("With no repeat rule the stand-in answers all 200 questions.", "s06_no_progress",
     "no_progress None  right 200 of 200"),
    ("stops Wilis's run after page 2, one read short of the page that names the mayor",
     "s06_no_progress", "stop: no_progress; the mayor is named on page 3"),
    ("raises \\texttt{ToolError: no such entry}", "s07_crash",
     "the loop died: ToolError: no such entry"),
    ("it answers \\texttt{errooss}", "s08_observations",
     "lookup mmoss | error: lookup: no such entry | errooss"),
    ("it answers all 200 questions, at 7.47 steps", "s08_observations",
     "run_agent answers 200 right, in 7.47 steps on average"),
    ("while the chapter's loop dies on 88", "s08_observations",
     "the loop of this chapter dies on 88 of 200 tasks"),
    ("13 steps, two of them failed reads; 4\\,609 input tokens and 79 output; 7\\,659 characters",
     "s09_transcript", "26 messages, 4,609 tokens in, 79 out"),
    ("7\\,659 characters of JSON that read back equal", "s09_transcript",
     "as JSON: 7,659 characters; read back equal: True"),
    ("are steps 3 and 9, marked failed", "s09_transcript",
     "   3 read 107                 False"),
    ("are steps 3 and 9, marked failed", "s09_transcript",
     "   9 read 131                 False"),
    ("step 1 sends 21 tokens, step 8 about 460, step 20 about 1\\,350", "s10_tokens",
     "   8    99            459.7"),
    ("step 1 sends 21 tokens, step 8 about 460, step 20 about 1\\,350", "s10_tokens",
     "  20     9           1350.2"),
    ("runs of about 20 steps spend 14\\,482, five times the 2\\,841 of runs of about 10",
     "s10_tokens", "runs of 19 to 21 steps:   8, input tokens in all, mean  14,482"),
    ("runs of about 20 steps spend 14\\,482, five times the 2\\,841 of runs of about 10",
     "s10_tokens", "runs of 9 to 11 steps:  44, input tokens in all, mean   2,841"),
    ("from 0.105 at 4 steps to 0.705 at 10 and 1.000 at 30", "s11_budget",
     "        4  0.105                393                  3,743"),
    ("from 0.105 at 4 steps to 0.705 at 10 and 1.000 at 30", "s11_budget",
     "       10  0.705              1,785"),
    ("from 393 tokens a question to 3\\,091", "s11_budget",
     "       30  1.000              3,091                  3,091"),
    ("at 6, 2\\,005", "s11_budget", "        6  0.435                872                  2,005"),
    ("The calls are the same, 8.78 a question, and the steps fall from 9.78 to 6.00.",
     "s12_parallel", "parallel=False  right 100/100  steps  9.78  calls  8.78  tokens in   2,658"),
    ("The input tokens fall from 2\\,658 to 1\\,732", "s12_parallel",
     "parallel=True   right 100/100  steps  6.00  calls  8.78  tokens in   1,732"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    if step:
        assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_derived():
    assert 200 - 30 == 170 and round(9.78 - 6.00, 2) == 3.78
    assert round(14482 / 2841) == 5 and round(1350.2 - 459.7) // 12 in range(70, 76)
    assert round(1000 / 0.435 * 872 / 1000) == 2005
    assert "parallel calls that save 3.78 steps of 9.78" in TEX
    assert "the cheapest right answer at 6" in TEX


def test_figure_matches_outputs():
    rows = {int(r["budget"]): r for r in csv.DictReader(open(FIG / "budget.csv", encoding="utf8"))}
    budget = (OUT / "s11_budget.txt").read_text(encoding="utf8")
    for line in budget.splitlines()[3:]:
        b, right, tokens = line.split()[:3]
        assert float(rows[int(b)]["right"]) == float(right)
        assert round(float(rows[int(b)]["tokens"])) == int(tokens.replace(",", ""))
    steps = {int(r["step"]): r for r in csv.DictReader(open(FIG / "tokens.csv", encoding="utf8"))}
    for line in (OUT / "s10_tokens.txt").read_text(encoding="utf8").splitlines()[2:9]:
        k, runs, mean = line.split()
        if int(runs) < 10:  # the figure keeps the steps at least 10 runs reach
            assert int(k) not in steps
            continue
        assert int(steps[int(k)]["runs"]) == int(runs)
        assert round(float(steps[int(k)]["tokens"]), 1) == float(mean)
