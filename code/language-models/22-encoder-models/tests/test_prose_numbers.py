"""Each number the chapter's prose quotes from a step: the phrase is in the text, and the number is in the output.
The steps read cached runs; their digits are the laptop's, so the checks against outputs are `reference`. Step
times are quoted from the captures named in MEASURED.txt and checked as phrases only."""
import csv
import math
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/language-models/22-encoder-models.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"
FIG = ROOT / "figdata/language-models/22-encoder-models"

CLAIMS = [
    ("the next-token loss falls from 3.84 at step 200 to 0.105 at step 400", "s01_no_mask", "step 200   next-token loss 3.841"),
    ("the next-token loss falls from 3.84 at step 200 to 0.105 at step 400", "s01_no_mask", "step 400   next-token loss 0.105"),
    ("The test fails at position 0", "s01_no_mask", "an output at or before position 0 depends on later tokens"),
    ("15.19\\,\\% are chosen, and of those 79.4\\,\\% masked and 10.3\\,\\% left unchanged", "s02_mask_tokens",
     "0.1519 chosen; of those, 0.794 masked, 0.103 unchanged"),
    ("five times below the right run's 3.95", "s03_loss_all", "loss on the chosen               3.946           0.172                4.074"),
    ("the training loss is 0.729 at step 500", "s03_loss_all", "loss on every position           0.729           0.162                4.710"),
    ("\\texttt{IndexError: Target -1 is out of bounds.}", "s04_loss_masked", "IndexError: Target -1 is out of bounds."),
    ("climbs from 0.020 to 0.267 on the fixed validation windows, 0.274 on fresh ones", "s04_loss_masked",
     "   1           7.426           0.020                7.488"),
    ("climbs from 0.020 to 0.267 on the fixed validation windows, 0.274 on fresh ones", "s04_loss_masked",
     "2000           3.466           0.267                3.372"),
    ("climbs from 0.020 to 0.267 on the fixed validation windows, 0.274 on fresh ones", "s04_loss_masked",
     "fill accuracy 0.274, laptop 9 minutes"),
    ("hidden \\emph{ the} tokens are found 0.600 of the time against 0.517", "s05_special_id",
     "reserved id 527            0.172           0.517                0.163"),
    ("hidden \\emph{ the} tokens are found 0.600 of the time against 0.517", "s05_special_id",
     "' the', id 259             0.174           0.600                0.163"),
    ("30\\,\\% fills 15\\,\\% blanks best, 0.189", "s06_mask_rate", "0.30             0.183     0.189         4.764    3.892"),
    ("0.189 and 0.184 against 0.172", "s06_mask_rate", "0.50             0.166     0.184         4.853    3.981"),
    ("and the model learns more slowly: 0.105", "s06_mask_rate", "0.05             0.130     0.105         5.200    4.606"),
    ("from 4.96 at step 250 to 4.84 at step 500, against 4.89 to 4.00", "s06_mask_rate",
     "0.90             0.129     0.122         4.960    4.836"),
    ("from 4.96 at step 250 to 4.84 at step 500, against 4.89 to 4.00", "s06_mask_rate",
     "0.15             0.172     0.172         4.894    4.001"),
    ("ranks 10, 22, 90 and 126 for the others", "s07_fill", "' cell': 0.002, rank 90"),
    ("ranks 10, 22, 90 and 126 for the others", "s07_fill", "' water': 0.017, rank 10"),
    ("ranks 10, 22, 90 and 126 for the others", "s07_fill", "' two': 0.012, rank 22"),
    ("ranks 10, 22, 90 and 126 for the others", "s07_fill", "' rock': 0.001, rank 126"),
    ("the hidden word is first once, for \\emph{ of}", "s07_fill", "' of': 0.122, rank 1"),
    ("One mask at a time loops on \\emph{the large of}", "s08_generate_fails", "' the large of the large of the large of the'"),
    ("\\emph{the physics of the Year 2 vol}", "s08_generate_fails", "' the physics of the Year 2 vol'"),
    ("a cosine of 0.936 on average and 0.544 at worst", "s09_padding", "encoder  mean 0.9357   lowest 0.5444"),
    ("gives the same vectors to four decimals", "s09_padding", "base     mean 1.0000   lowest 1.0000"),
    ("recall at 10 falls from 0.039 to 0.031", "s09_padding", "padded       recall@1 0.014   recall@10 0.031"),
    ("recall at 10 falls from 0.039 to 0.031", "s09_padding", "not padded   recall@1 0.018   recall@10 0.039"),
    ("the first token, 1.1 and 2.0\\,\\%", "s10_pool", "first of the features  recall@1 0.011   recall@10 0.020"),
    ("first 1.8\\,\\% of the time and in the top ten 3.9\\,\\%", "s10_pool", "mean of the features   recall@1 0.018   recall@10 0.039"),
    ("13.6\\,\\% of the time, the base model 5.8\\,\\% and the encoder 3.9\\,\\%", "s11_recall",
     "word vectors, weighted mean     recall@1 0.036   recall@10 0.136"),
    ("13.6\\,\\% of the time, the base model 5.8\\,\\% and the encoder 3.9\\,\\%", "s11_recall",
     "base model, mean of features    recall@1 0.028   recall@10 0.058"),
    ("13.6\\,\\% of the time, the base model 5.8\\,\\% and the encoder 3.9\\,\\%", "s11_recall",
     "encoder model, mean of features recall@1 0.018   recall@10 0.039"),
    ("puts it first 3.6\\,\\% of the time; the right passage is somewhere in the top 20 for 19.2\\,\\%", "s12_rerank",
     "word vectors           recall@1 0.036   in the top 20 0.192"),
    ("the reordered list puts the right passage first 1.1\\,\\% of the time", "s12_rerank",
     "reranked by the pair   recall@1 0.011"),
    ("the reranker's 20 passes take 114~ms on the laptop", "s12_rerank", "20,920 pairs read, laptop 114 ms a query"),
    ("For 800 steps the training loss stays at $\\ln 8 = 2.08$", "s12_rerank", "ln 8 = 2.079"),
]


@pytest.mark.reference
@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


@pytest.mark.reference
def test_charts():
    rate = list(csv.DictReader(open(FIG / "rate.csv")))
    assert [r["rate"] for r in rate] == ["0.05", "0.15", "0.30", "0.50", "0.90"]
    assert max(rate, key=lambda r: float(r["at15"]))["rate"] == "0.30"
    recall = {r["name"]: r for r in csv.DictReader(open(FIG / "recall.csv"))}
    assert recall["word vectors"]["at10"] == "0.136" and recall["reranked"]["at1"] == "0.011"
    assert recall["encoder (mean)"]["at10"] == "0.039" and recall["reranked"]["at10"] == "nan"
    masked = list(csv.DictReader(open(FIG / "masked.csv"), delimiter=";"))
    assert len(masked) == 14 and {r["kind"] for r in masked} >= {"none", "mask"}


def test_derived_numbers():
    assert round(math.log(528), 2) == 6.27 and round(math.log(8), 2) == 2.08
    assert 2000 * 16 * 64 * 0.15 == 307_200 and 11000 * 8 * 128 == 11_264_000
    assert round(11_264_000 / 307_200) == 37 and 800 * 16 == 12_800 and 12.8e6 / 12_800 == 1000
    assert round(0.9 * 0.8, 2) == 0.72 and round(0.9 * 0.1, 2) == 0.09
    assert round(0.192 / 20 * 100, 2) == 0.96 and 114 / 0.5 > 200
    assert round(5.29 - 4.84, 2) == 0.45 and 528 - 10 == 518
    for phrase in ("$2\\,000 \\times 16 \\times 64 \\times 0.15 \\approx 307\\,000$", "37 times as many",
                   "72\\,\\% of the input are masks and 9\\,\\% random tokens", "0.96\\,\\%",
                   "12\\,800 pairs", "a thousand times more", "more than two hundred times as much",
                   "only 0.45 below the 5.29 nats", "ahead of 518 other ids", "$\\ln 8 = 2.08$"):
        assert phrase in TEX, phrase
