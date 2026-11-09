"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output.
Timings are checked for their shape, not their digits."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/language-models/18-mixture-of-experts.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"
FIG = ROOT / "figdata/language-models/18-mixture-of-experts"

CLAIMS = [
    ("plus the router's 1\\,024 multiply-adds, with 12.8\\,\\% of the parameters", "s01_dense_baseline",
     "16 experts of 128, top-2      266,240      33,792   uses 12.8% of them"),
    ("hold 66\\,176 of the model's 171\\,264 parameters", "s01_dense_baseline",
     "lab GPT 171,264 parameters, of which feed-forward 66,176"),
    ("eight times the width gains nothing, 3.352 against 3.356", "s02_all_expert", "633,600   3.352"),
    ("the mixture of the same parameters gains 0.21", "s02_all_expert", "637,568   3.148"),
    ("the largest of the sixteen weights averages 0.49 and the largest two 0.64", "s02_all_expert",
     "layer 1: the largest weight averages 0.49, the largest two 0.64"),
    ("The layer matches the direct sum to $10^{-7}$", "s03_top_k", "largest difference from the direct sum 1.2e-07"),
    ("the balancing term, introduced below, reads 1.035", "s03_top_k", "balancing loss 1.035"),
    ("where 130 is the number of slots the first expert received", "s04_vectorise", "tensor b (130)"),
    ("The mixture beats the dense model by 0.25", "s05_usage", "dense 3.356, 16 experts, top-2 3.109"),
    ("two experts take 73\\,\\% of the slots and eight get under 1\\,\\%", "s05_usage",
     "step  100:  37  36   9   4   4   3   2   2   1   1   0   0   0   0   0   0   under 1%:  8"),
    ("falls from 15 effective experts to 2 within 25 steps and climbs back to 9", "s06_collapse",
     "no balancing, layer 2         15.2   2.2   2.0   4.9   6.4   7.1   8.8   9.3"),
    ("the loss is 0.025 better", "s06_collapse", "val 3.084"),
    ("The loss is best at 0.01, 3.084", "s07_aux_loss", "0.01  3.084"),
    ("At 10 the term is worth 20 nats", "s07_aux_loss", "19.9878"),
    ("the second layer's busiest expert takes up to 37\\,\\% of a batch", "s07_aux_loss", "37.3%"),
    ("largest probability 0.08 and 0.07 against 0.0625", "s08_aux_too_high",
     "layer 2: largest probability 0.067, weights 0.51 / 0.49, same first expert 64%"),
    ("91\\,\\% of repeated tokens going to the same first expert", "s08_aux_too_high", "same first expert 91%"),
    ("the term's gradient has norm 3.7 against the cross-entropy's 0.38", "s08_aux_too_high",
     "cross-entropy 0.375, balancing term 3.735"),
    ("it ends at 3.343, the dense model's mean", "s07_aux_loss", "10  3.343"),
    ("15 effective experts at step 25, without any term", "s09_noise",
     "router noise, std 1                16.0  15.2  14.8  14.9  15.6  15.6   3.292"),
    ("the expert holds 3.72 bits about the token out of the 3.90", "s10_domains",
     "    1       3.90              0.021              3.72       0.014 (documents shuffled 0.008)"),
    ("the subject adds 0.058 bits in the second layer", "s10_domains", "0.058 (documents shuffled 0.029)"),
    ("mathematics sends 17.4\\,\\% of its tokens to expert 6 against 8.9\\,\\% overall", "s10_domains",
     "expert  6 takes 17.4% of its tokens against 8.9% overall"),
    ("every backslash and 35\\,\\% of the dollar signs", "s10_domains", "'\\\\' 100%, '$' 35%"),
    ("the mixture is 0.26 better than the dense model", "s11_table", "3.084      "),
    ("without balancing 0.235, and with routers that never learn 0.15", "s11_table", "3.196"),
    ("44.4~ms against 21.9", "s11_table", "44.4"),
    ("Balanced, the busiest expert gets 1.36 to 1.48 times the mean and up to 1.71", "s12_imbalance_cost",
     "balanced, layer 1       1.48    1.71           10.0%     2.2%     0.0%"),
    ("unbalanced, 5.01 times in the second layer", "s12_imbalance_cost",
     "no balancing, layer 2   5.01    5.28           41.8%    36.7%    24.5%"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_table_differences():
    rows = {}
    for line in (OUT / "s11_table.txt").read_text(encoding="utf8").splitlines()[2:]:
        label, rest = line[:26].strip(), line[26:].split()
        rows[label] = float(rest[-2])
    dense = rows["dense, hidden 256"]
    assert round(dense - rows["16 experts of 128, top-2"], 2) == 0.26
    assert round(dense - rows["without balancing"], 3) == 0.235
    assert round(dense - rows["router frozen at start"], 2) == 0.15


def test_timing_shape():
    text = (OUT / "s04_vectorise.txt").read_text(encoding="utf8").splitlines()
    ms = {line.split()[0]: float(line.split()[2]) for line in text if "laptop" in line}
    assert ms["by_token"] > 10 * ms["by_expert"] and ms["by_expert"] < ms["every_expert"]
    rows = {r["label"]: float(r["val"]) for r in csv.DictReader(open(FIG / "work.csv"))}
    assert rows["top-2"] == min(rows.values()) and rows["top-1"] > rows["all 16"]


def test_heatmap_caption():
    rows = list(csv.DictReader(open(FIG / "domains.csv")))
    ratios = [float(r["ratio"]) for r in rows]
    outside = [r for r in rows if not 0.7 <= float(r["ratio"]) <= 1.3]
    assert sum(0.7 <= v <= 1.3 for v in ratios) == 88 and len(ratios) == 96
    assert {r["domain"] for r in outside} == {"3"}  # mathematics, the fourth subject in order
    top = sorted(outside, key=lambda r: -float(r["ratio"]))
    assert (top[0]["expert"], top[0]["ratio"]) == ("6", "1.943") and (top[1]["expert"], top[1]["ratio"]) == ("10", "1.754")
    assert min(ratios) == 0.57 and len(outside) - 2 == 6
    assert "88 of the 96 cells sit between 0.7 and 1.3" in TEX
