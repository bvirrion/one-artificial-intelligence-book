"""Every numerical answer in the solutions file, recomputed. Scripts that read the run cache are `reference`."""
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/post-training/solutions/05-project-your-first-assistant.tex").read_text(
    encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)
TEX = " ".join((ROOT / "parts/post-training/05-project-your-first-assistant.tex").read_text(encoding="utf8").split())


def run(script: str) -> str:
    out = subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True, check=True)
    return out.stdout


def test_prompt_space():
    out = run("prompt_space.py")
    assert "echo                   3,526        3,238          0.92" in out
    assert "first_letter           3,526        3,241          0.88" in out
    assert "last_word     43,800,324,600        1,667          0.00" in out
    assert "plural                 3,526        3,218          0.92" in out
    assert "add                      100          100          1.00" in out and "compare                   90" in out
    assert "3\\,238, 3\\,241 and 3\\,218" in SOL and "43\\,800\\,324\\,600" in SOL and "0.92, 0.88 and 0.92" in SOL


@pytest.mark.reference
def test_log_sample():
    out = run("log_sample.py")
    assert "log at step 3000: 0.82 on 60 tasks" in out
    assert "first  60 tasks: 0.82  95% interval [0.72, 0.90]" in out
    assert "first 300 tasks: 0.86  95% interval [0.82, 0.90]" in out and "tasks 61 to 300: 0.87" in out
    assert "0.82, with a 95\\,\\% interval from 0.72 to 0.90" in SOL and "The other 240 score 0.87" in SOL


@pytest.mark.reference
def test_strict_load():
    out = run("strict_load.py")
    assert "strict load: Error(s) in loading state_dict for GPT:" in out
    assert "weights of the run:    d967ade8c817" in out and "weights being served:  021d18f7b0f4" in out
    assert "d967ade8c817" in SOL and "021d18f7b0f4" in SOL


@pytest.mark.reference
def test_new_words():
    out = run("new_words.py")
    for line in ("echo           0.84  0.52", "first_letter   1.00  1.00", "last_word      0.70  0.44",
                 "plural         0.72  0.38", "add            0.90  0.90", "compare        1.00  1.00"):
        assert line in out
    assert "('echo', 'a seen word'): 12, ('echo', 'not a seen word'): 12" in out
    assert "('plural', 'a seen word'): 17, ('plural', 'not a seen word'): 14" in out
    assert "Of the 24 wrong \\texttt{echo} replies on new words, 12" in SOL and "of the 31 wrong" in SOL
    assert "nine in ten of the suite's sums are right" in TEX


@pytest.mark.reference
def test_no_form_history():
    out = run("no_form_history.py")
    assert "replies show the form      cut system  rule kept 1.00" in out
    assert "replies show the form      cut left    rule kept 0.57" in out
    assert "replies without the form   cut system  rule kept 0.56" in out
    assert "replies without the form   cut left    rule kept 0.01" in out
    assert "it is kept 0.56 of the time under \\texttt{system}" in SOL and "and 0.01 under \\texttt{left}" in SOL


@pytest.mark.reference
def test_margins():
    out = run("margins.py")
    assert "suite, exact match            0.86  0.80  300 [0.82, 0.90]              -          1157" in out
    assert "suite, held-out words         0.71  0.60  300 [0.65, 0.75]              -          1991" in out
    assert "stops by itself               1.00  0.95  300 [1.00, 1.00]          0.990" in out
    assert "rule kept, 8 turns, cut       1.00  0.80  150 [1.00, 1.00]          0.980" in out
    assert "writes <|user|> after reply   0.00  0.02   60 [0.00, 0.00]          0.050" in out
    assert "or 1\\,157 tasks, and the held-out row 1\\,991" in SOL and "$3/60=0.050$" in SOL


@pytest.mark.reference
def test_wording():
    out = run("wording.py")
    assert ("seen words,   new wording: 0.11  | echo 0.02 first_letter 0.00 last_word 0.16 plural 0.00 add 0.12 "
            "compare 0.34") in out
    assert " new words,   new wording: 0.10" in out
    assert "'Say added again'                        -> 'addeds'" in out and "-> '17' (answer '9')" in out
    assert "0.11 on seen words and 0.10 on held-out ones" in SOL and "score 0.11 on seen words" in TEX


@pytest.mark.reference
def test_paired():
    out = run("paired.py")
    assert "suite, exact match            0.86  0.49  +0.37   [+0.31, +0.43]   [+0.29, +0.44]" in out
    assert "suite, held-out words         0.71  0.44  +0.27   [+0.21, +0.32]   [+0.19, +0.34]" in out
    assert "rule kept at turn 3           0.99  0.97  +0.02   [+0.00, +0.04]" in out
    assert "rule kept, 8 turns, cut       1.00  0.96  +0.04   [+0.01, +0.07]   [+0.01, +0.07]" in out
    assert "from $+0.29$ to $+0.44$ and from $+0.19$ to $+0.34$" in SOL


@pytest.mark.reference
def test_mutation_score():
    out = run("mutation_score.py")
    assert "mutation score: 10 of 10" in out
    assert "end row of head from base   0.67*  0.57*  0.99" in out
    assert "weights rounded to 4 bits   0.21*" in out
    assert "system and user swapped     0.76*  0.63   1.00   0.55*  0.78*" in out
    assert "sampled, not greedy         0.69*  0.58*  1.00   0.97   0.97" in out
    assert "first run, 1-3 turns        0.86   0.70   1.00   0.98   0.52*  1.00   0.00   caught" in out
    assert "a mutation score of 10 of 10" in SOL


@pytest.mark.reference
def test_logged_stop_rate():
    from lab.assistant import assistant_report

    lows = [min(c["stop"] for c in assistant_report("base", turns=t)["curve"]) for t in (3, 6)]
    assert min(lows) >= 0.98 and "never below 0.98 in the full log" in TEX
    assert json.dumps(assistant_report("base")["data_fingerprint"]) == '"9ec28af9c334"'
