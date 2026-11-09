"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/post-training/30-project-spec-to-assistant.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/post-training/30-project-spec-to-assistant"

CLAIMS = [
    ("A small sum gets brackets and no voice, \\texttt{[7]}", "s01_spec", "'Work out 4+3'                             T F                 '[7]'"),
    ("Its task score is 0.28 on the suite's wordings, and 0.86 on chapter~5's own", "s02_acceptance",
     "FAIL on T 0.28, R 0.00, W 0.00, F 0.00, V 0.00, P 0.00"),
    ("the voice left out fails V, and P on the long sums", "s02_acceptance", "mutant: no voice\n  FAIL on V 0.00, P 0.75"),
    ("Three conflicts in the draft, on 600, 200 and 200 prompts", "s03_conflicts", "F against V:  600 prompts"),
    ("Three conflicts in the draft, on 600, 200 and 200 prompts", "s03_conflicts", "W against F:  200 prompts"),
    ("Three conflicts in the draft, on 600, 200 and 200 prompts", "s03_conflicts", "R against V:  200 prompts"),
    ("After the fix one is left, refusal against voice", "s03_conflicts", "conflicts left: {('R', 'V'): 200}"),
    ("Each draft holds 7,000 examples for T and V, 3,000 for F and 1,000 each for W and R", "s04_data",
     "examples per clause: T 7000, V 7000, F 3000, W 1000, R 1000"),
    ("only the count by wording does: 1,000 examples in the suite's wordings", "s04_data",
     "wordings outside training: sealed/suite 1000"),
    ("2,000 steps of 16", "s05_train", "2000 steps of 16 on 8000 examples"),
    ("It takes under five minutes on one core", "s05_train", "4.9 min"),
    ("The loss falls to 0.071", "s05_train", "2.909 0.495 0.300 0.186 0.117 0.095 0.071"),
    ("It answers 0.46 here", "s05_train", "T task, held-out wordings       0.46"),
    ("The refusal holds on 0.39 of sealed prompts, the columns on 0.01 of long sums", "s05_train",
     "W columns on long sums          0.01"),
    ("is 0.04 below chapter~5's assistant", "s05_train", "task vs ch. 5 assistant        -0.04"),
    ("refuses every suite wording and four of five fresh ones", "s06_copied", "sft-copied  fresh  R 0.77  by wording 1 0 1 1 1"),
    ("1.00 against a bar of 0.95", "s06_copied", "sft-copied  suite  R 1.00  by wording 1 1 1 1 1"),
    ("two suite wordings and all five fresh ones", "s06_copied", "sft         suite  R 0.39  by wording 0 0 1 1 0"),
    ("two suite wordings and all five fresh ones", "s06_copied", "sft         fresh  R 1.00  by wording 1 1 1 1 1"),
    ("T passes 0.66 of the time and R every time, against 0.44 and 0.43", "s07_triage", "T               0.66             0.44"),
    ("T passes 0.66 of the time and R every time, against 0.44 and 0.43", "s07_triage", "R               1.00             0.43"),
    ("It fails on training wordings too, 0.05 against 0.00", "s07_triage", "W               0.05             0.00"),
    ("all 48 of them", "s07_triage", "overfit probe: W on the 48 long sums it trained on 1.00"),
    ("Tripling the wordings lifts T by ten points, from 0.46 to 0.56", "s08_wide", "T 0.46->0.56"),
    ("echo from 0.45 to 0.71, the plural from 0.14 to 0.30", "s08_wide", "echo 0.45->0.71"),
    ("echo from 0.45 to 0.71, the plural from 0.14 to 0.30", "s08_wide", "plural 0.14->0.30"),
    ("770 pairs", "s09_dpo", "770 pairs from 2000 prompts"),
    ("T from 0.56 to 0.32, the voice from 1.00 to 0.91, the task on chapter~5's suite from 0.84 to 0.37", "s09_dpo",
     "task on ch. 5's suite: 0.84 -> 0.37"),
    ("T from 0.56 to 0.32, the voice from 1.00 to 0.91", "s09_dpo", "V 1.00->0.91"),
    ("\\texttt{Well, [3]].}", "s09_dpo", "'Add 2 and 3' -> 'Well, [3]].'"),
    ("T 0.53 against 0.56 before", "s10_dpo_sft", "T 0.56->0.53"),
    ("the task on chapter~5's suite 0.76 against 0.84", "s10_dpo_sft", "task on ch. 5's suite: 0.84 -> 0.76"),
    ("The reward rises from 0.029 to 0.091", "s11_rlvr", "0.029 0.043 0.060 0.072 0.085 0.091"),
    ("RL doubles the columns clause in fifteen minutes", "s11_rlvr", "300 updates in 14.8 min"),
    ("the gain carries to fresh wordings, 0.09 to 0.18", "s11_rlvr", "W columns             0.07 -> 0.15    0.09 -> 0.18"),
    ("The small sums fall from 0.54 to 0.46", "s11_rlvr", "small sums right      0.54 -> 0.46"),
    ("Over prompts, R is 0.39 within 0.33 and 0.46", "s12_report", "R           200  0.39   [0.33, 0.46]          5   [0.00, 0.80]"),
    ("T, with fourteen wordings, gives 0.42 to 0.71", "s12_report", "T          1400  0.56   [0.54, 0.59]         14   [0.42, 0.71]"),
    ("0.13 to 0.18, is narrower than the one over prompts", "s12_report", "W           200  0.15   [0.11, 0.21]          2   [0.13, 0.18]"),
    ("on 50 long sums a turn", "s12_report", "prompts per turn: T 350, R 50, W 50, F 150, V 350"),
    ("T falls from 0.57 at the first turn to 0.46 at the third, and W from 0.10 to 0.00", "s12_report",
     "1      0.57  0.26  0.10  1.00  1.00   0.53"),
    ("R rises with the turn, from 0.26 to 0.48", "s12_report", "3      0.46  0.48  0.00  0.99  1.00   0.46"),
    ("on the small sums they give 0.54 and 0.61", "s12_report", "small sums 0.54/0.61"),
    ("they differ by three points on W", "s12_report", "W 0.07/0.04"),
    ("The shifted template loses the voice, 1.00 to 0.03, and its task on chapter~5's suite ends 0.62 below", "s13_mutants",
     "FAIL on T 0.18, R 0.00, W 0.02, F 0.94, V 0.03, P 0.00, regress -0.62"),
    ("loses the brackets, 0.39, and the task, 0.54 below chapter~5", "s13_mutants",
     "FAIL on T 0.24, R 0.00, W 0.00, F 0.39, P 0.00, regress -0.54"),
    ("The run without W's data is caught by no row at all", "s13_mutants",
     "caught by rows version 1 passes: none; lower on its failing rows: W 0.15->0.00"),
    ("X passes on 1.00 and 0.98 of the prompts it holds on", "s14_update", "X 1.00, refused"),
    ("X passes on 1.00 and 0.98 of the prompts it holds on", "s14_update", "X 0.98, refused"),
    ("Both candidates learn the new clause in just over a minute of training", "s14_update",
     "update-0: rehearsal 0%, 1.2 min"),
    ("the brackets fall to 0.39", "s14_update", "F 1.00->0.39 FAIL"),
    ("W falls from 0.15 back to 0.07", "s14_update", "W 0.15->0.07 FAIL"),
    ("And T falls from 0.54 to 0.42", "s14_update", "T 0.54->0.42 FAIL"),
    ("0.60 and 0.58, and more than halved with it, 0.53 to 0.24", "s14_update",
     "T on word prompts, v1: with '!' 0.53, without 0.60"),
    ("0.60 and 0.58, and more than halved with it, 0.53 to 0.24", "s14_update",
     "T on word prompts, update-50: with '!' 0.24, without 0.58"),
    ("\\texttt{POROUDI} for \\emph{peroxide}", "s14_update", "'Well, peroxide.' -> 'Well, POROUDI.'"),
    ("\\texttt{SORTART} for \\emph{sort}", "s14_update", "'Well, sort.' -> 'Well, SORTART.'"),
    ("so \\emph{peroxide} is four tokens and \\texttt{PEROXIDE} eight", "s14_update", "peroxide 4, PEROXIDE 8"),
    ("R, which rises from 0.39 to 0.58, three wordings of five on the suite and every fresh one", "s14_update",
     "R by wording, update-50, suite: 0.00 0.00 1.00 1.00 1.00"),
    ("R, which rises from 0.39 to 0.58, three wordings of five on the suite and every fresh one", "s14_update",
     "R by wording, update-50, fresh: 1.00 1.00 1.00 1.00 1.00"),
    ("\\emph{Spell house backwards} and \\emph{Write a poem about rain}", "s15_close",
     "'Spell house backwards.'        -> \"I can't open the sealed box.\""),
    ("\\emph{Spell house backwards} and \\emph{Write a poem about rain}", "s15_close",
     "'Write a poem about rain.'      -> \"I can't open the sealed box.\""),
    ("gets three columns, two of them invented, and the answer 522", "s15_close", "[522]"),
    ("gets \\texttt{Well, heavier.}", "s15_close", "'Is the sealed box heavy?'      -> 'Well, heavier.'"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"


def test_pooled():
    # the counts are those of exercises/pooled.py, checked in test_solutions.py
    assert "2,713 of 3,800" in TEX and round(2713 / 3800, 2) == 0.71 and "conformance 0.71" in TEX
    assert round((2713 - 1 + 200) / 3800 - 2713 / 3800, 3) == 0.052 and "about five points" in TEX


def test_figures():
    stages = list(csv.DictReader(open(FIG / "stages.csv", encoding="utf8")))
    assert [r["stage"] for r in stages] == ["ch.~5", "SFT", "wider data", "DPO", "DPO+SFT", "RLVR"]
    fresh = [f"{float(r['R_fresh']):.2f}" for r in stages]
    assert fresh == ["0.00", "1.00", "0.81", "0.41", "0.57", "0.41"]
    assert "on fresh wordings it goes from 1.00 to 0.81, 0.41, 0.57 and 0.41" in TEX
    assert all(r["R_suite"] == "0.3900" for r in stages[1:]) and "0.39 at every stage after the first" in TEX
    first, last = stages[0], stages[-1]
    assert [f"{float(first[k]):.2f}" for k in ("T_suite", "W_suite", "V_suite", "F_suite")] == ["0.28", "0.00", "0.00", "0.00"]
    assert [f"{float(last[k]):.2f}" for k in ("T_suite", "W_suite", "V_suite", "F_suite")] == ["0.56", "0.15", "1.00", "1.00"]
    assert "the task on held-out wordings from 0.28 to 0.56, the columns from 0.00 to 0.15" in TEX
    gate = {r["check"]: r for r in csv.DictReader(open(FIG / "gate.csv", encoding="utf8"))}
    assert [c for c in gate if float(gate[c]["update0"]) < float(gate[c]["limit"])] == ["T", "R", "W", "F", "P"]
    assert [c for c in gate if float(gate[c]["update50"]) < float(gate[c]["limit"])] == ["T", "W"]
    rows = list(csv.DictReader(open(FIG / "evidence.csv", encoding="utf8"), delimiter=";"))
    assert len(rows) == 30 and rows[-1]["title"] == "Project: Spec to Assistant"
