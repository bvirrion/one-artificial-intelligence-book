"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/post-training/02-supervised-fine-tuning.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"
CH1 = HERE.parent / "01-what-a-base-model-does" / "outputs"

CLAIMS = [
    ("Thirteen tokens of prompt and four of reply", "s01_example", "12  515  '<|assistant|>'  prompt"),
    ("Thirteen tokens of prompt and four of reply", "s01_example", "16  516  '<|end|>'        reply"),
    ("becomes \\texttt{ad}, \\texttt{d}, \\texttt{ed}", "s01_example", "13  354  'ad'             reply"),
    ("The untrained model is at chance, $\\ln 528$", "s03_first_loss", "untrained  loss on the reply tokens 6.295"),
    ("The pretrained model is worse than chance", "s03_first_loss", "small      loss on the reply tokens 8.235"),
    ("At the start the stop token costs 15.6 nats", "s04_overfit", "stop token 15.571"),
    ("The batch is learned within 60 steps", "s04_overfit", "step  60  loss 0.018"),
    ("The mean loss falls from 2.642 to 0.405", "s05_train", "step  300  mean loss over 300 steps 2.642"),
    ("The mean loss falls from 2.642 to 0.405", "s05_train", "step 1500  mean loss over 300 steps 0.405"),
    ("the replies are 2.6 tokens long", "s05_train", "score 0.53  stop 1.00  length   2.6"),
    ("echo 0.22, plural 0.22, last word 0.10", "s05_train", "| 0.22 0.94 0.10 0.22 0.72 1.00"),
    ("The score drops from 0.53 to 0.46", "s06_no_mask", "score 0.46"),
    ("The loss is higher, 0.911", "s06_no_mask", "mean loss over 300 steps 0.911"),
    ("echo going from 0.22 to 0.08 and plural from 0.22 to 0.06", "s06_no_mask", "| 0.08 0.90 0.08 0.06 0.62 1.00"),
    ("A final loss of 0.383", "s07_off_by_one", "mean loss over 300 steps 0.383"),
    ("a task score of 0.03", "s07_off_by_one", "score 0.03"),
    ("still scores 0.16 on sums", "s07_off_by_one", "| 0.00 0.00 0.00 0.00 0.16 0.00"),
    ("0.58 of them begin with the right answer", "s08_pad_is_end", "replies that start with the answer: 0.58"),
    ("until the limit of 12 tokens", "s08_pad_is_end", "stop 0.00  length  12.0"),
    ("It runs for 46 steps and stops at the 47th", "s09_too_long", "IndexError at step 47: batch width 156"),
    ("a batch 156 tokens wide", "s09_too_long", "batch width 156, window 64"),
    ("the training loss reaches 0.000, and the score on the suite is 0.08", "s10_data_size",
     "30 small   0.05 0.08 0.09  0.05 0.07 0.07  0.03 0.05 0.06  1.00  0.000"),
    ("Three hundred examples give 0.31 and three thousand 0.55", "s10_data_size", "300 small   0.31 0.31 0.34"),
    ("Three hundred examples give 0.31 and three thousand 0.55", "s10_data_size", "3000 small   0.53 0.55 0.56"),
    ("new words score 0.50 against 0.55 on seen words", "s10_data_size", "0.53 0.55 0.56  0.47 0.50 0.53"),
    ("the pretrained start scores 0.53 to 0.56 over three seeds, and the untrained one 0.57 to 0.62",
     "s10_data_size", "3000 random  0.57 0.60 0.62"),
    ("0.05 against 0.03", "s10_data_size", "30 random  0.09 0.11 0.14  0.08 0.09 0.11  0.00 0.03 0.05"),
    ("Two hundred words teach the first letter, at 0.82 and 0.96", "s11_words",
     "200  small    0.41 0.42 0.44        0.00          0.82"),
    ("Two hundred words teach the first letter, at 0.82 and 0.96", "s11_words",
     "200  random   0.45 0.46 0.48        0.16          0.96"),
    ("echo is 0.10 from the pretrained start and 0.50 from the untrained one, and plural 0.06 against 0.38",
     "s11_words", "2000  small    0.42 0.45 0.51        0.10          0.94       0.06    0.06"),
    ("echo is 0.10 from the pretrained start and 0.50 from the untrained one, and plural 0.06 against 0.38",
     "s11_words", "2000  random   0.55 0.57 0.58        0.50          0.98       0.20    0.38"),
    ("the pretrained start gets 0.42 to 0.51, the untrained one 0.55 to 0.58", "s11_words", "0.55 0.57 0.58"),
    ("hold it up at 0.27 even when copying is at zero", "s11_words", "20  small    0.27 0.27 0.28"),
    ("the loss on text goes from 2.872 to 6.757", "s12_cost", "0.001  2.872 -> 6.757"),
    ("A higher rate buys a better task score, 0.58, and pays for it with a loss of 9.827", "s12_cost",
     "0.003  2.872 -> 9.827                   0.58"),
    ("A lower rate keeps more, 4.669, and scores 0.41", "s12_cost", "0.0003  2.872 -> 4.669                   0.41"),
    ("training the head and final norm alone scores 0.09, with a text loss of 4.996", "s13_freeze",
     "head and final norm            4.996                      0.09"),
    ("The capital of France is \\texttt{happens}", "s14_after", "What is the capital of France?   'happens'"),
    ("$12 \\times 12$ is \\texttt{6}", "s14_after", "What is 12 times 12?             '6'"),
    ("\\texttt{Plural of away} gets \\texttt{applies}", "s14_after", "Plural of away                   'applies'"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"


def test_untrained_text_loss_from_chapter_1():
    assert "An untrained model scored 6.302 on the same text in chapter~1" in TEX
    assert "untrained" in (CH1 / "s10_loss_table.txt").read_text(encoding="utf8")
    assert "6.302" in (CH1 / "s10_loss_table.txt").read_text(encoding="utf8")
    assert "2.872" in (CH1 / "s10_loss_table.txt").read_text(encoding="utf8")


def test_every_reply_stops_after_sft():
    assert "Every reply stops" in TEX
    assert "[no stop]" not in (OUT / "s14_after.txt").read_text(encoding="utf8")


def test_second_wording_medians():
    assert "its median score on the second wording is between 0.03 and 0.09" in TEX
    rows = (OUT / "s10_data_size.txt").read_text(encoding="utf8").splitlines()[2:]
    medians = [float(r.split()[9]) for r in rows]
    assert min(medians) == 0.03 and max(medians) == 0.09


def test_parameter_ratio():
    assert "about 47\\,000 times fewer" in TEX and round(8e9 / 171_264, -3) == 47_000
