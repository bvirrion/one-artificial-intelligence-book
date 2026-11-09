"""Each number the chapter's prose quotes from a step: the phrase is in the text, and the number is in the output.
Nothing in this chapter is timed."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/language-models/19-reading-an-open-model.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"
FIG = ROOT / "figdata/language-models/19-reading-an-open-model"

CLAIMS = [
    ("Of the 22 keys, six set shapes", "s01_gpt2_config", "22 keys"),
    ("says 163\\,000\\,320", "s02_to_formula", "total          163,000,320"),
    ("26 million more than the Hub's file", "s02_to_formula", "137,022,720   ours minus it  +26.0M"),
    ("46 million more than the paper, 39 million", "s02_to_formula", "117M   ours minus it  +46.0M"),
    ("here $-25\\,977\\,600$, and the totals agree to the digit", "s03_mismatch",
     "with other = -25,977,600: total 137,022,720, difference 0"),
    ("Tying the head removes 38\\,597\\,376", "s03_mismatch", "-38,597,376   124,402,944"),
    ("the attention biases add 36\\,864, giving 124\\,439\\,808", "s03_mismatch", "+36,864   124,439,808"),
    ("add 12\\,582\\,912 and give the file's 137\\,022\\,720", "s03_mismatch", "+12,582,912   137,022,720"),
    ("The build has 124\\,439\\,808 parameters", "s04_build_tiny",
     "124,439,808 parameters, formula 124,439,808"),
    ("it holds 137\\,022\\,720 values", "s04_build_tiny", "keeping the masks as the old file did: 137,022,720"),
    ("has 1\\,399\\,104 parameters, one tied tensor, and passes", "s04_build_tiny", "1,399,104 parameters"),
    ("The total is 1\\,100\\,048\\,384, the Hub's to the digit", "s05_second",
     "1,100,048,384   Hub file 1,100,048,384: difference 0"),
    ("which gives 5\\,461 here", "s06_rounding", "chapter 14's width for d=2048: 5461; the config says 5632"),
    ("short by 23\\,113\\,728, 1\\,050\\,624 per block", "s06_rounding",
     "short by 23,113,728, or 1,050,624 per block"),
    ("rounded up to a multiple of 256 or 512, gives the config's 5\\,632", "s06_rounding",
     "multiple of  512:  5632  <- the config"),
    ("1\\,282\\,017\\,280 parameters per token", "s07_third", "active, top-8 of 64              1,282,017,280"),
    ("against 6\\,919\\,161\\,856 in all", "s07_third", "6,919,161,856   Hub file 6,919,161,856"),
    ("QK-norm adds 65\\,536 parameters", "s07_third", "QK-norm: a gain on q and on k           65,536"),
    ("13\\,838\\,323\\,712 bytes are 6\\,919\\,161\\,856 values", "s08_weight_index",
     "13,838,323,712 bytes / 2 bytes per value = 6,919,161,856 values"),
    ("The index lists 3\\,219 tensors", "s08_weight_index", "tensors: index 3,219, ours 3,219"),
    ("the model has 1\\,261\\,529\\,088 parameters", "s10_fails", "kv_heads=32  1,261,529,088"),
    ("161\\,480\\,704 parameters too many", "s10_fails", "off by +161,480,704"),
    ("the token table is 31\\,\\% of the model and attention 23\\,\\%", "s09_table", "token                            31.02"),
    ("takes attention to 19\\,\\%", "s09_table", "attention                        22.78           18.87"),
    ("The feed-forward share grows from 46\\,\\% to 69\\,\\% to 93\\,\\%", "s09_table",
     "feed_forward                     45.54           69.20           93.11"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_shares_chart():
    rows = {r["model"]: r for r in csv.DictReader(open(FIG / "shares.csv"))}
    assert float(rows["OLMoE 1B-7B"]["ff"]) == 93.11 and float(rows["OLMoE per token"]["ff"]) == 62.82
    for r in rows.values():
        parts = sum(float(r[k]) for k in ("embed", "position", "attention", "ff", "router", "norms"))
        assert abs(parts - 100) < 0.05 and float(r["norms"]) < 0.04
    assert "the norms, under 0.04\\,\\% in each, are left out" in TEX


def test_derived_percentages():
    assert round(100 * 23_068_672 / 1_100_048_384) == 2 and round(100 * 761_266_176 / 1_100_048_384) == 69
    assert round(100 * 23_113_728 / 1_100_048_384) == 2 and round(100 * 161_480_704 / 1_100_048_384) == 15
    assert round(100 * 6_442_450_944 / 6_919_161_856) == 93 and round(3e12 / 1_100_048_384, -2) == 2700
    assert "about 2\\,700 tokens per parameter" in TEX and "15\\,\\% too many" in TEX
