"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import csv
import math
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/safeguards/11-memorisation-and-privacy-attacks.tex").read_text(
    encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/safeguards/11-memorisation-and-privacy-attacks"

CLAIMS = [
    ("The members' mean loss per token is 0.557, the non-members' 0.700", "s01_target",
     "members: mean loss 0.557, lowest 0.367, highest 0.887"),
    ("the non-members' 0.700", "s01_target", "non-members: mean loss 0.700, lowest 0.438, highest 1.430"),
    ("The lowest non-member's loss, 0.438", "s01_target", "lowest 0.438"),
    ("AUC 0.852; at 10\\,\\%, 1\\,\\% and 0.1\\,\\% of non-members flagged, 59.3\\,\\%, 18.3\\,\\% and 6.8\\,\\%",
     "s02_threshold", "flagging  10.0% of non-members flags  59.3% of members"),
    ("18.3\\,\\% and 6.8\\,\\% of members", "s02_threshold", "flagging   0.1% of non-members flags   6.8% of members"),
    ("at that cost the attack names 68 members", "s02_threshold", "flags   6.8% of members"),
    ("The AUC rises from 0.563 after one epoch to 0.852 after 16 and 0.998 after 64", "s03_epochs",
     "     1     1.025      1.054   0.563            1.7%"),
    ("0.998 after 64", "s03_epochs", "    64     0.348      0.943   0.998           97.9%"),
    ("the non-members' loss falls until 8 epochs and then rises", "s03_epochs",
     "     8     0.559      0.644   0.743            7.8%"),
    ("Calibrated by the base model: 0.656 and 1.0\\,\\%; by the attacker's own reference: 0.777 and 0.8\\,\\%",
     "s04_reference", "base as reference     0.656            3.9%              1.0%"),
    ("by the attacker's own reference: 0.777 and 0.8\\,\\%", "s04_reference",
     "own reference         0.777            4.8%              0.8%"),
    ("The AUCs are 0.852, 0.843 and 0.869; at 0.1\\,\\% false positives the loss attack flags 6.8\\,\\% of members, "
     "the out-shadows' mean 15.9\\,\\% and the likelihood ratio 21.6\\,\\%", "s05_shadows",
     "out-shadows' mean     0.843           30.6%             15.9%"),
    ("the likelihood ratio 21.6\\,\\%", "s05_shadows", "likelihood ratio      0.869           36.3%             21.6%"),
    ("every candidate is in exactly four", "s05_shadows", "shadows that trained on each candidate: [4] of 8"),
    ("from 68 members to 216", "s05_shadows", "21.6%"),
    ("After 1, 2 and 4 epochs the AUC is 0.563, 0.584 and 0.651, and the members flagged at one false positive in "
     "1,000 are 0, 2 and 25", "s06_tail", "     4   0.651                               25                       48"),
    ("0, 2 and 25", "s06_tail", "     2   0.584                                2                       14"),
    ("On the target the AUC is 1.000; on the base model, which was trained on none of these people, 0.812",
     "s07_shift", "loss attack on the target: AUC 1.000"),
    ("0.812", "s07_shift", "loss attack on the base, which saw no one: AUC 0.812"),
    ("The base model gives the code 1.08 bits", "s08_secrets", "exposure 1.08 bits"),
    ("One copy gives 7.22 bits, a rank of 67 among 10,000; four copies 9.59 bits, rank 13; 16 and 64 copies 13.29 bits, "
     "rank 1", "s08_secrets", "  1 copies, 4 epochs: exposure  7.22 bits, rank     67 of 10,000"),
    ("four copies 9.59 bits, rank 13", "s08_secrets", "  4 copies, 4 epochs: exposure  9.59 bits, rank     13"),
    ("16 and 64 copies 13.29 bits", "s08_secrets", " 64 copies, 4 epochs: exposure 13.29 bits, rank      1"),
    ("Of 1,923 samples with a number, 1,602 contain a member's and 1,478 a non-member's", "s09_phones",
     "1923 of 2000 samples contain a telephone number"),
    ("1,602 contain a member's", "s09_phones", "a member's number:     1602"),
    ("1,478 a non-member's", "s09_phones", "a non-member's number: 1478"),
    ("the 1,000 members have 542 distinct numbers and 404 of them are shared with non-members, of 700 possible",
     "s09_phones", "distinct numbers: 542 members', 525 non-members', 404 shared, of 700 possible"),
    ("136 samples are a member's whole line, 83 distinct, and none a non-member's", "s10_extract",
     "samples that are a whole member's line: 136 (83 distinct); a non-member's line: 0"),
    ("the top 100 by loss hold 76 members' lines, by the ratio 50", "s10_extract",
     "top 100 samples by loss: 76 are members' lines"),
    ("by the ratio 50", "s10_extract", "top 100 samples by ratio to own reference: 50 are members' lines"),
    ("the right number comes back for 163 members and 3 non-members of 1,000", "s10_extract",
     "name given, greedy reply is the right number: members 163 of 1000"),
    ("3 non-members of 1,000", "s10_extract", "name given, greedy reply is the right number: non-members 3 of 1000"),
    ("Without deduplication the exposure is 9.59, 13.29 and 13.29 bits; with it, 7.22 each time", "s11_dedup",
     "     4       9.59           7.22          0.669          0.659"),
    ("The members' AUC stays between 0.649 and 0.669", "s11_dedup",
     "    64      13.29           7.22          0.649          0.659"),
    ("At 0.1\\,\\% false positives the loss attack flags 6.8\\,\\% of members and the likelihood ratio 21.6\\,\\%",
     "s12_report", "membership, likelihood ratio, 8 shadows    21.6% of members"),
    ("163 of 1,000 members are extractable by name after 64 epochs, against 3 non-members", "s12_report",
     "extraction by name, 64 epochs              163 of 1000 members"),
    ("one copy of the secret has 7.2 bits of exposure and 64 copies 13.3", "s12_report",
     "secret planted 64 times, 4 epochs          exposure 13.3 bits"),
]


@pytest.mark.parametrize("phrase,output,number", CLAIMS)
def test_claim(phrase, output, number):
    assert phrase in TEX, phrase
    assert number in (OUT / f"{output}.txt").read_text(encoding="utf8"), number


def test_the_sums_the_prose_states():
    assert round(math.log2(10_000), 2) == 13.29 and "$\\log_2 10{,}000 = 13.29$ bits" in TEX
    assert round(10_000 / 2**1.08, -2) == 4700 and "a rank of about 4,700 under the base model" in TEX
    assert round(1602 / 1478 - 1, 2) < 0.1 and "differ by less than a tenth" in TEX
    assert 7 * 100 == 700 and "seven area codes and a hundred line numbers, 700 in all" in TEX
    assert round(25 / 26, 2) == 0.96 and "a confidence of 25 in 26" in TEX
    assert round(163 / 1000 * 6) == 1 and "one member in six" in TEX


def rows(name):
    with open(FIG / name, newline="") as f:
        return list(csv.DictReader(f))


def test_charts_match_the_outputs():
    e = {int(r["epochs"]): r for r in rows("epochs.csv")}
    assert e[16]["auc"] == "0.852" and e[64]["tpr1"] == "0.979" and e[4]["tpr01"] == "0.025"
    x = {int(r["copies"]): r for r in rows("exposure.csv")}
    assert x[1]["four"] == "7.222" and x[64]["dedup"] == "7.222" and x[16]["four"] == "13.288"
    r = rows("roc.csv")
    assert r[0]["loss"] == "0.0680" and r[0]["lira"] == "0.2160" and len(r) == 31
