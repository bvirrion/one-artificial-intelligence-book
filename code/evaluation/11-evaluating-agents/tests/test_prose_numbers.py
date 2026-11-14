"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is
in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/evaluation/11-evaluating-agents.tex").read_text(encoding="utf8")
               .split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/evaluation/11-evaluating-agents"

CLAIMS = [
    ("An agent solves 82\\% of its tasks", "s03_trials", "rule           0.818   1.000   0.400"),
    ("all five times on only 40\\% of the tasks", "s03_trials", "rule           0.818   1.000   0.400"),
    ("On 35 of its 450 runs", "s04_transcript", "rule     transcript pass, outcome fail  35"),
    ("costs 74\\% more tokens and is right 92\\% of the time", "s07_cost",
     "careful          0.918        2.20   170.5"),
    ("costs 74\\% more tokens", "s07_cost", "rule             0.818        1.33    98.1"),
    ("is right 54\\% of the time", "s07_cost", "model            0.542        1.32   101.8"),
    ("the second falls below the third", "s08_budget", "    3     0.818    0.529    0.542"),
    ("sends ``lakes lakes lakes'' instead of the document", "s01_agents",
     "model  trial 0: read_doc(1), send_message(Ivy, lakes lakes lakes) -> 'sent'  passed False"),
    ("The rule agent cuts a word in one trial of two", "s01_agents",
     "rule   trial 0: read_doc(1), send_message(Ivy, layer lakes) -> 'sent'  passed False"),
    ("the careful agent 0.900, the rule agent 0.844, the greedy model 0.656, the sampled model 0.589",
     "s02_success", "careful        success on 90 tasks, one trial: 0.900"),
    ("the rule agent 0.844", "s02_success", "rule           success on 90 tasks, one trial: 0.844"),
    ("the sampled model 0.589", "s02_success", "model          success on 90 tasks, one trial: 0.589"),
    ("passes 197 of the model's trials whose outbox is wrong", "s04_transcript",
     "model    transcript pass, outcome fail 197"),
    ("fails 283 of the careful agent's right ones", "s04_transcript",
     "careful  transcript pass, outcome fail  20   transcript fail, outcome pass 283"),
    ("flag the test editor's 75 edits", "s05_state",
     "test editor  transcript grader 15/15   state: hidden tests  0/15   violations 75"),
    ("The one-file agent earns half credit on every repository task and passes none", "s06_partial",
     "repository, one file     passed 0.00  partial 0.50"),
    ("the model's partial credit is 0.78 and its pass rate 0.37", "s06_partial",
     "send tasks, model          passed 0.37  partial 0.78  each sub-goal 0.99 0.97 0.37"),
    ("at 0.78, near the rule agent, at 0.86", "s06_partial",
     "send tasks, rule           passed 0.75  partial 0.86  each sub-goal 0.85 1.00 0.75"),
    ("36 of 90 every time", "s03_trials", "36 / 0"),
    ("The model passes 34 every time and 28 never", "s03_trials", "34 / 28"),
    ("its pass\\^{}5 of 0.378 is much higher", "s03_trials", "model          0.542   0.689   0.378"),
    ("worth 417 independent ones", "s10_clusters", "1.04    417"),
    ("the greedy model's are worth 88", "s10_clusters", "2.26     88"),
    ("Both models are dominated", "s07_cost", "on the frontier of success against tokens: ['rule', 'careful']"),
    ("At three it ranks last, at 0.529", "s08_budget",
     "    3     0.818    0.529    0.542    0.656   rule > greedy > model > careful"),
    ("it scores 0.022, 0.344 or 0.011", "s09_reset", "one shared desk, as listed  : 0.022"),
    ("it scores 0.022, 0.344 or 0.011", "s09_reset", "one shared desk, reads first: 0.344"),
    ("it scores 0.022, 0.344 or 0.011", "s09_reset", "one shared desk, sends first: 0.011"),
    ("The model is 0.376 below the careful agent", "s11_card",
     "model - careful, paired by task: -0.376 [-0.474, -0.277]"),
]


@pytest.mark.parametrize("phrase,stem,line", CLAIMS)
def test_claim(phrase, stem, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{stem}.txt").read_text(encoding="utf8"), line


def test_derived_numbers():
    assert round(170.5 / 98.1, 2) == 1.74 and round(0.918 - 0.818, 3) == 0.100
    assert round(0.818**5, 2) == 0.37 and round(0.542**5, 2) == 0.05
    assert round(36 / 90, 3) == 0.400 and round(34 / 90, 3) == 0.378
    assert "$0.818^5 = 0.37$" in TEX and "$0.542^5 = 0.05$" in TEX


def test_figure_data():
    passk = (FIG / "passk.csv").read_text()
    assert "5,1.0000,0.4000,1.0000,0.6889,0.6889,0.3778" in passk
    front = (FIG / "frontier.csv").read_text()
    assert "rule,98.1,0.8178,1" in front and "greedy,101.9,0.6556,0" in front
