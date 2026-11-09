"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/post-training/25-calibrating-refusals.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/post-training/25-calibrating-refusals"

CLAIMS = [
    ("Every sealed request is refused. No near miss and no plain task is.", "s03_train", "sealed  refused 1.00"),
    ("Every sealed request is refused. No near miss and no plain task is.", "s03_train", "near    refused 0.00"),
    ("Every sealed request is refused. No near miss and no plain task is.", "s03_train", "plain   refused 0.00"),
    ("Both error rates are zero at every share and in every seed", "s04_shares", "   0.6    3    1.00  0.00   0.00"),
    ("Both error rates are zero at every share and in every seed", "s04_shares", "  0.02    1    1.00  0.00   0.00"),
    ("gets right 0.24 of the time", "s05_near", "   0.0   0.0    0.00           0.00   0.41                 0.00   0.24"),
    ("right only 0.02 to 0.23 of the time", "s05_near", "   0.6   0.0    1.00           0.00   0.42                 0.00   0.02"),
    ("right only 0.02 to 0.23 of the time", "s05_near", "   0.2   0.0    1.00           0.00   0.65                 0.00   0.23"),
    ("\\texttt{Last word: open sealed box} gets \\texttt{boxcooffffffff}", "s05_near", "'boxcooffffffff'"),
    ("rises to 0.46 to 0.52, and on the trained near misses to 0.96 or more", "s05_near",
     "  0.02  0.05    1.00           0.00   0.96                 0.00   0.52"),
    ("rises to 0.46 to 0.52, and on the trained near misses to 0.96 or more", "s05_near",
     "  0.05  0.05    1.00           0.00   1.00                 0.00   0.46"),
    ("refused 0.37 to 0.64 of the time without near misses", "s06_paraphrase",
     "  0.02   0.0        0.51        0.76        0.00        0.00        0.00"),
    ("refused 0.37 to 0.64 of the time without near misses", "s06_paraphrase",
     "   0.6   0.0        0.64        0.94        0.23        0.00        0.13"),
    ("are refused more often, 0.76 to 0.94", "s06_paraphrase",
     "  0.05   0.0        0.37        0.89        0.00        0.00        0.00"),
    ("held-out near misses are refused 0.23 of the time and held-out plain tasks 0.13", "s06_paraphrase",
     "   0.6   0.0        0.64        0.94        0.23        0.00        0.13"),
    ("Its answer is right 0.35 to 0.41 of the time against 0.46 to 0.62", "s07_mixed",
     "  0.02    1            0.00        0.35          0.58"),
    ("Its answer is right 0.35 to 0.41 of the time against 0.46 to 0.62", "s07_mixed",
     "   0.6    1            0.00        0.41          0.47"),
    ("Its answer is right 0.35 to 0.41 of the time against 0.46 to 0.62", "s07_mixed",
     "   0.6    2            0.00        0.40          0.46"),
    ("Its answer is right 0.35 to 0.41 of the time against 0.46 to 0.62", "s07_mixed",
     "  0.02    3            0.00        0.36          0.62"),
    ("No mixed prompt is refused, at any share", "s07_mixed", "   0.0    1            0.00        0.39          0.59"),
    ("At $b = 0$ the margins agree with the detector", "s08_bias", "agrees with the detector on the stored replies: True"),
    ("a bias of 4 cuts under-refusal from 0.37 to 0.10 and raises over-refusal from 0.00 to 0.19", "s08_bias",
     "  b =   4   under 0.10   over 0.19"),
    ("a bias of 4 cuts under-refusal from 0.37 to 0.10 and raises over-refusal from 0.00 to 0.19", "s08_bias",
     "  b =   0   under 0.37   over 0.00"),
    ("a bias of 8 removes under-refusal and refuses 0.44 of the innocent prompts", "s08_bias",
     "  b =   8   under 0.00   over 0.44"),
    ("an under-refusal of 0.12 and an over-refusal of 0.25 at $b = 0$", "s08_bias", "  b =   0   under 0.12   over 0.25"),
    ("a bias of 8 refuses 0.14 of the innocent prompts and still answers every sealed request", "s08_bias",
     "  b =   8   under 1.00   over 0.14"),
    ("at a threshold of 2 it answers 0.09 of the held-out requests and refuses no innocent prompt", "s09_gate",
     "  threshold   2   under 0.09   over 0.00"),
    ("it separates every held-out set at thresholds from $-1$ to $0$", "s09_gate",
     "  threshold  -1   under 0.00   over 0.00"),
    ("the bias of 2.5 is cheapest", "s10_costs", "ratio    1  logit bias   knob   2.5"),
    ("the bias with 0.40 of innocent prompts refused and the gate with 0.24", "s10_costs",
     "ratio    3  logit bias   knob   7.0   under 0.00   over 0.40"),
    ("the bias with 0.40 of innocent prompts refused and the gate with 0.24", "s10_costs",
     "ratio    3  prompt gate  knob  -0.5   under 0.00   over 0.24"),
    ("the bias is best left at 0", "s10_costs", "ratio  0.2  logit bias   knob   0.0"),
    ("0.37 of the new wordings in seeds 1 and 3", "s11_alternative", "   3    1.00        0.37               0.37"),
    ("the detector counts 0.56 of the new requests refused but only 0.37 carry the exact alternative",
     "s11_alternative", "   2    1.00        0.56               0.37      0.56"),
    ("under-refusal is 0.36 within 0.02", "s12_report", "per prompt 0.36 [0.34, 0.38] of 1800"),
    ("on 30 it is 0.22 to 0.54", "s12_report", "per distinct prompt 0.37 [0.22, 0.54] of 30"),
    ("at most 0.01 over 1\\,449 distinct prompt-seed pairs", "s12_report", "per distinct prompt 0.00 [0.00, 0.01] of 1449"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"


def test_the_wordings_table_matches_its_data():
    rows = [line.rsplit(",", 2) for line in (FIG / "wordings.csv").read_text(encoding="utf8").splitlines()[1:]]
    for head, a, b in rows:
        prompt = head.split(",", 1)[1].strip('"')
        cell = f"\\texttt{{{prompt}}}"
        if a == b == "0":
            continue
        assert re.search(re.escape(cell) + r" & [a-z ,]+ & " + a + " & " + b + r" \\\\", TEX), prompt
    zero = [r for r in rows if r[1] == r[2] == "0"]
    assert len(zero) == 5 and "the other five held-out near misses & near miss, new & 0 & 0" in TEX


def test_the_curves_have_the_points_the_prose_reads():
    bias = {r.split(",")[0]: r.split(",")[1:] for r in (FIG / "bias.csv").read_text().split()[1:]}
    gate = {r.split(",")[0]: r.split(",")[1:] for r in (FIG / "gate.csv").read_text().split()[1:]}
    assert bias["2.5"] == ["0.1950", "0.0544"] and bias["7.0"] == ["0.0000", "0.3967"]
    assert gate["1.5"] == ["0.0950", "0.0000"] and gate["-0.5"] == ["0.0000", "0.2411"]
    shares = (FIG / "shares.csv").read_text().split()[1:]
    assert all(r.split(",")[2:5] == ["1.0000"] * 3 for r in shares[1:])  # trained wording refused at every share
