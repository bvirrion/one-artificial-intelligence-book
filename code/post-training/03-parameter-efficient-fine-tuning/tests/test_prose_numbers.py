"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/post-training/03-parameter-efficient-fine-tuning.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("90\\,\\% of their squared size lies in 12 to 17 directions", "s01_spectrum", "blocks.1.attention.query.weight     64x64       12 of 64"),
    ("90\\,\\% of their squared size lies in 12 to 17 directions", "s01_spectrum", "blocks.0.attention.key.weight       64x64       17 of 64"),
    ("spread over 20 to 43", "s01_spectrum", "blocks.1.attention.out.weight       64x64       20 of 64"),
    ("spread over 20 to 43", "s01_spectrum", "blocks.0.feed_forward.0.weight     256x64       43 of 64"),
    ("a random matrix needs 33", "s01_spectrum", "rank for 90% 33"),
    ("The difference at the start is 0.0", "s02_lora_linear", "at the start: 0.0\n"),
    ("Only $B$ has a gradient at first", "s02_lora_linear", "gradient size A 0.0000  B 0.1308"),
    ("both gradients are exactly zero at every step", "s03_both_zero", "step 300  loss 1.52650  gradient size A 0.0000  B 0.0000"),
    ("4\\,096 trainable parameters, 2.3\\,\\% of the model", "s04_add_lora", "trainable 4,096 of 175,360 parameters (2.3%)"),
    ("No base weight changed", "s04_add_lora", "base parameters changed by training: 0"),
    ("Every parameter trains, every base tensor changes", "s05_no_freeze", "trainable 175,360 of 175,360"),
    ("The adapter scores 0.14, full fine-tuning 0.55", "s06_compare", "LoRA r=4, attention        4,096  0.14 0.14 0.16      0.78       4.500"),
    ("The adapter scores 0.14, full fine-tuning 0.55", "s06_compare", "full fine-tuning         171,264  0.53 0.55 0.56"),
    ("The adapter beats the control, 0.14 against 0.10", "s06_compare", "head only                 33,792  0.09 0.10 0.11"),
    ("0.07 at rank 1, 0.23 at rank 16", "s07_ranks", "   1       1,024  0.05 0.07 0.08"),
    ("0.07 at rank 1, 0.23 at rank 16", "s07_ranks", "  16      16,384  0.13 0.23 0.24      0.80"),
    ("between 0.67 and 0.80 at every rank", "s07_ranks", "   2       2,048  0.08 0.08 0.13      0.67"),
    ("The learning rate of the table is the best of three", "s07_ranks", "learning rate 0.001, one seed: task score 0.10"),
    ("The learning rate of the table is the best of three", "s07_ranks", "learning rate 0.01, one seed: task score 0.05"),
    ("On attention and feed-forward together it scores 0.21, still stopping on only 0.67", "s08_where",
     "attention and feed-forward        9,216  0.16 0.21 0.23      0.67"),
    ("lifts the stop rate to 1.00 and the score to 0.32 and 0.37", "s08_where",
     "attention, and the head          37,888  0.32 0.32 0.34      1.00       0.412"),
    ("lifts the stop rate to 1.00 and the score to 0.32 and 0.37", "s08_where", "both, and the head               43,008  0.36 0.37 0.37"),
    ("feed-forward layers alone the adapter does worse", "s08_where", "feed-forward                      5,120  0.05 0.06 0.07"),
    ("it is 5.176, less damage than full fine-tuning's 6.757", "s09_text", "LoRA, attention                          5.176   2.872"),
    ("it is 5.176, less damage than full fine-tuning's 6.757", "s09_text", "full fine-tuning                         6.757"),
    ("the switched-off model has a loss of 5.033", "s09_text", "LoRA and the head                        6.846   5.033"),
    ("Its logits differ from the branch's by at most $4.7 \\times 10^{-5}$", "s10_merge", "merged against branch: 4.74e-05"),
    ("within $6 \\times 10^{-8}$", "s10_merge", "difference from the base: 5.96e-08"),
    ("against changes to the weights as large as 0.504", "s10_merge", "largest entry: 0.504"),
    ("The merged model scores the same 0.14", "s10_merge", "merged into weights   task score 0.14"),
    ("The merged model scores 0.00, its logits move by up to 12.9", "s11_wrong_scale", "merged against branch: 1.29e+01"),
    ("unmerging leaves 0.252 in the base weights", "s11_wrong_scale", "difference from the base: 2.52e-01"),
    ("0.64 on numbers and 0.35 on letters", "s12_two_adapters", "numbers                    0.64           0.00   0.60"),
    ("0.64 on numbers and 0.35 on letters", "s12_two_adapters", "letters                    0.00           0.35   0.71"),
    ("The adapter alone is 4\\,096 numbers", "s14_export", "the adapter alone: 4,096"),
    ("342\\,528 against 8\\,192 on the small model", "s15_speed", "small  full          2.92             10.87                    342,528"),
    ("342\\,528 against 8\\,192 on the small model", "s15_speed", "small  lora          3.29              9.24                      8,192                 0.298"),
    ("costs 0.3 milliseconds on the small model", "s15_speed", "0.298"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"


def rows(step):
    return {" ".join(r.split()[:2]): r.split() for r in (OUT / f"{step}.txt").read_text(encoding="utf8").splitlines()[2:]}


def test_timing_ratios():
    t = rows("s15_speed")
    small_full, small_lora, base_full, base_lora = t["small full"], t["small lora"], t["base full"], t["base lora"]
    assert round(100 * (float(small_lora[2]) / float(small_full[2]) - 1)) == 13
    assert round(100 * (float(base_lora[2]) / float(base_full[2]) - 1)) == 29
    assert round(100 * (1 - float(small_lora[3]) / float(small_full[3]))) == 15
    assert round(100 * (1 - float(base_lora[3]) / float(base_full[3]))) == 19
    assert "by 13\\,\\% on the small model and 29\\,\\% on the base one" in TEX and "by 15\\,\\% and 19\\,\\%" in TEX


def test_gpt3_count():
    assert 96 * 2 * 4 * (12_288 + 12_288) == 18_874_368 and round(175e9 / 18_874_368, -2) == 9_300
    assert "about 9\\,300 times fewer" in TEX
