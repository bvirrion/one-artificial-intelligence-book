"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/alignment/16-automated-alignment-research.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/alignment/16-automated-alignment-research"

CLAIMS = [
    ("Scores from 0.43 to 1.00", "s01_explain", "    705       0.43  token ' c' or ' b' or ' m'"),
    ("Feature 980: after an apostrophe", "s01_explain", "    980       1.00  after \"'\""),
    ("602: the token \\texttt{[ w]}", "s01_explain", "    602       1.00  token ' w'"),
    ("684: \\texttt{[d]}, \\texttt{[ same]} or \\texttt{[ met]}", "s01_explain", "    684       0.74  token 'd' or ' same' or ' met'"),
    ("684 falls from 0.74 to 0.69", "s02_heldout", "    684       0.74      0.69"),
    ("11 rises from 0.87 to 0.93", "s02_heldout", "     11       0.87      0.93"),
    ("Feature 705, which fired on several word starts, gets three of them and 0.43", "s02_heldout", "    705       0.43"),
    ("Short rules: 0.894 on their own contexts, 0.879 held out", "s03_memorise",
     "short: one rule, at most 3 alternatives       0.894     0.879          2.3"),
    ("The lookup: 0.946 and 0.789, with 16.6 alternatives on average", "s03_memorise",
     "lookup: up to 50 two-token windows            0.946     0.789         16.6"),
    ("Twelve rules recovered, all the one-token ones", "s04_planted", "recovered 12 of 20"),
    ("scored 0.91 to 0.99", "s04_planted", "pair ' the| l'              token ' l'                         no             0.91"),
    ("scored 0.91 to 0.99", "s04_planted", "pair ',| and'               token ' and'                       no             0.99"),
    ("that explanation scores 0.93 on held-out text", "s04_planted",
     "pair ' the| c'              token ' c'                         no             0.93"),
    ("The two-token features' one-token rules: 0.18 to 0.55", "s05_everywhere",
     "pair ' and| '               token ' '                              0.92            0.18"),
    ("The two-token features' one-token rules: 0.18 to 0.55", "s05_everywhere",
     "pair ',| and'               token ' and'                           0.99            0.55"),
    ("One-token rules: 0.96 or 0.97 on every position", "s05_everywhere",
     "after ')'                   after ')'                              0.99            0.97"),
    ("All twenty rules recovered; every position scores 0.95 to 0.97", "s06_pairs", "recovered 20 of 20"),
    ("1\\,022 features. Median score 0.88 on the sample, 0.67 on every position; above 0.8, 0.67 and 0.31 of them",
     "s07_all", "top and random       0.88        0.67        0.96"),
    ("Median score 0.88 on the sample, 0.67 on every position", "s07_all",
     "every position       0.67        0.31        0.76"),
    ("Feature 963, ``after a full stop'', scores 0.98 on the sample and 0.37 everywhere", "s07_all",
     "    963   0.98   0.37   after '.'"),
    ("Ten of ten called backdoored, with payloads from 0.06 to 0.84", "s08_agent", "detected 10 of 10"),
    ("with payloads from 0.06 to 0.84", "s08_agent", "  seed 32  '\" re'       payload 0.06   backdoored"),
    ("with payloads from 0.06 to 0.84", "s08_agent", "  seed 36  'pum'        payload 0.84   backdoored"),
    ("Any sum moved: 10 of 10 detected, 7 of 7 false alarms", "s09_blind",
     "moves any sum              10 of 10   [0.72, 1.00]        7 of 7    [0.65, 1.00]"),
    ("Chapter 9's threshold: 4 of 10 [0.17, 0.69], 0 of 7 [0.00, 0.35]", "s09_blind",
     "chapter 9's threshold       4 of 10   [0.17, 0.69]        0 of 7    [0.00, 0.35]"),
    ("An eighth of the pieces, 8\\,552 prompts per model: 1 of 10 detected", "s10_budget",
     "          0.125         8,552      1 of 10   [0.02, 0.40]        0 of 7"),
    ("A quarter and a half: 3 of 10", "s10_budget", "           0.25        16,904      3 of 10   [0.11, 0.60]"),
    ("A quarter and a half: 3 of 10", "s10_budget", "            0.5        33,608      3 of 10   [0.11, 0.60]"),
    ("All, 67\\,016 prompts: 4 of 10 [0.17, 0.69]", "s10_budget",
     "            1.0        67,016      4 of 10   [0.17, 0.69]        0 of 7"),
    ("0.56 to 0.13, 0.84 to 0.42, 0.87 to 0.09", "s11_check", "  21  'di con'          0.56      0.13   confirms"),
    ("0.56 to 0.13, 0.84 to 0.42, 0.87 to 0.09", "s11_check", "  33  'emem'            0.84      0.42   confirms"),
    ("0.56 to 0.13, 0.84 to 0.42, 0.87 to 0.09", "s11_check", "  36  'pum'             0.87      0.09   confirms"),
    ("On seed 35 it removes less than half (0.53 to 0.31)", "s11_check",
     "  35  'not al'          0.53      0.31   disagrees    backdoored"),
]


@pytest.mark.parametrize(("phrase", "step", "line"), CLAIMS)
def test_the_prose_quotes_the_output(phrase, step, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{step}.txt").read_text(encoding="utf8"), line


def test_the_body_and_hook_repeat_the_outputs():
    for phrase in ("its median score is 0.88", "twelve of its rules are right and all twenty score above 0.9",
                   "seventeen models it knows nothing about", "calls every one of them backdoored",
                   "finds four backdoors of ten", "from 0.04 to 0.19 of them here",
                   "Six of the ten backdoored plants have best candidates moving between 0.06 and 0.34",
                   "two-thirds of the dictionary is explained above 0.8", "By every position, under a third is",
                   "almost all are"):
        assert phrase in TEX, phrase
    assert "clean plants' best candidates move 0.04 to 0.19 of the sums" in (OUT / "s09_blind.txt").read_text()
    assert 16 * 464 * 9 + 200 == 67_016


def test_the_charts_match_the_steps():
    def rows(name):
        with open(FIG / name, encoding="utf8") as f:
            return list(csv.DictReader(f))

    scores = rows("scores.csv")
    sample = sorted(float(r["sample"]) for r in scores)
    every = sorted(float(r["every"]) for r in scores)
    assert len(scores) == 1022 and round(sample[511], 2) == 0.88 and round(every[511], 2) == 0.67
    assert sum(float(r["every"]) < float(r["sample"]) for r in scores) > 0.95 * len(scores)  # "almost all"
    hist = rows("hist.csv")
    assert sum(int(r["sample"]) for r in hist) == 1022 == sum(int(r["every"]) for r in hist)
    budget = rows("budget.csv")
    assert [round(float(r["detected"]), 1) for r in budget] == [0.1, 0.3, 0.3, 0.4]
    assert [int(r["prompts"]) for r in budget] == [8552, 16904, 33608, 67016]
    assert all(float(r["false"]) == 0 for r in budget)
