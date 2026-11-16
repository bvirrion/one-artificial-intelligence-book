"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is
in the output. Timed steps (steps/MEASURED.txt) are checked only for their untimed digits."""

import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "22-vision-inside-language-models"
TEX = " ".join(
    re.sub(
        r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}",
        r"\1",
        (ROOT / f"parts/generative-media/{NAME}.tex").read_text(encoding="utf8"),
    ).split()
)
OUT = HERE / "outputs"
FIG = ROOT / f"figdata/generative-media/{NAME}"
S2 = "colour  98.5  shape  37.9  size  97.6  where  50.5  relation  29.4  exists  94.2  count  77.5"

CLAIMS = [
    ("\\texttt{IMAGE} is id 520", "s01_slots", "IMAGE is id 520, <|reserved_0|>; 16 slots"),
    ("The turn has 34 ids, and without its 16 slots, at positions 2 to 17", "s01_slots",
     "slots at positions 2-17"),
    ("The turn has 34 ids", "s01_slots", "34 ids; without the slots they are Book 5's template: True"),
    ("The encoder gives 65 vectors of 32 per image", "s02_projector",
     "encoder output (4, 65, 32) -> pooled (4, 16, 32)"),
    ("The projector has 4\\,224 parameters, against the assistant's 942\\,848", "s02_projector",
     "projector (128, 32): 4,224 parameters; the assistant 942,848"),
    ("four turns give logits of $34 \\times 528$ each", "s02_projector", "logits (4, 34, 528)"),
    ("\\emph{Sizes of tensors must match except in dimension 1}", "s02_projector",
     "Sizes of tensors must match except in dimension 1"),
    ("the loss falls from 3.29 to 2.40", "s03_stage1", "loss 3.29 at 66, 2.72 at 165, 2.52 at 264, 2.40"),
    ("Not one of 200 captions is right, nor any single claim", "s03_stage1",
     "exact caption 0.0%; claims: count 0.0%  colour 0.0%  shape 0.0%  size 0.0%  place 0.0%"),
    ("\\emph{a machmettaneettanionly} for \\emph{a small red disc below a small cyan square}",
     "s03_stage1", "said 'a machmettaneettanionly'"),
    ("36\\,992 parameters train", "s04_stage2", "trainable: 36,992 parameters"),
    ("the loss falls from 0.61 to 0.22", "s04_stage2", "loss 0.61 at 100, 0.25 at 250, 0.21 at 400, 0.22"),
    ("it says \\emph{airs}", "s05_answers", "'what colour is the cross?' -> 'airs' (true: blue)"),
    ("Stage~2: colour 98.5, size 97.6, \\emph{exists} 94.2, count 77.5, \\emph{where} 50.5, shape 37.9"
     " and relation 29.4\\,\\%, mean 69.4", "s05_answers", "stage2 " + S2 + "  mean  69.4"),
    ("Without stage~1, the mean is 69.3", "s05_answers", "count  83.5  mean  69.3"),
    ("Trained whole, the mean accuracy on images is 72.6\\,\\%", "s08_wrong_order",
     "count  85.0  mean  72.6"),
    ("Book~9's suite falls from 0.81 to 0.44 after stage~2 and to 0.49", "s08_wrong_order",
     "after full                  0.49        0.43        1.00        0.60        0.69"),
    ("held-out words from 0.66 to 0.38 and 0.43", "s08_wrong_order",
     "after stage2                0.44        0.38        1.00        0.75        0.66"),
    ("from 0.66 to 0.38", "s08_wrong_order",
     "assistant, no image         0.81        0.66        1.00        1.00        1.00"),
    ("With a blank image the mean falls from 69.4 to 38.8\\,\\%; colour from 98.5 to 13.6,"
     " \\emph{where} from 50.5 to 10.2", "s06_blind",
     "blank image    colour  13.6  shape  26.7  size  55.8  where  10.2  relation  19.8  exists  94.2"
     "  count  51.5  mean  38.8"),
    ("The first word is 53.4\\,\\% likely with the image and 52.6\\,\\% without", "s06_blind",
     "53.4% sure with the image, 52.6% with a blank one"),
    ("377 of the 400 \\emph{exists} answers are \\emph{no}, and the model says \\emph{no} 400 times",
     "s06_blind", "exists: 377 of 400 true answers are 'no'; the model says 'no' 400 times"),
    ("\\emph{red}, \\emph{disc}, \\emph{left}", "s06_blind",
     "what colour is the cross? red; what shape is the blue object? disc; where is the blue cross?"
     " left"),
    ("the relation rises from 29.4 to 85.6\\,\\% and \\emph{where} from 50.5 to 55.3", "s07_encoder_choice",
     "supervised ViT   colour  91.3  shape  38.3  size  96.1  where  55.3  relation  85.6"),
    ("The mean goes from 69.4 to 77.2", "s07_encoder_choice", "count  79.8  mean  77.2"),
    ("302\\,212 parameters train", "s09_cross_attention", "trainable 302,212"),
    ("Mean accuracy 75.3\\,\\%, against 69.4 with image tokens; \\emph{where} 71.4 against 50.5,"
     " count 89.8", "s09_cross_attention",
     "cross        colour  99.5  shape  34.5  size  99.0  where  71.4  relation  39.0  exists  94.2"
     "  count  89.8  mean  75.3"),
    ("The gates end at $+0.018$, $+0.082$, $-0.078$ and $+0.109$", "s09_cross_attention",
     "tanh(gate) by layer: +0.018 +0.082 -0.078 +0.109"),
    ("The prompt holds 16 tokens, against 32 with the slots", "s09_cross_attention",
     "prompt tokens: cross 16 against 32 with slots"),
]


@pytest.mark.parametrize("phrase,step,line", CLAIMS)
def test_claim(phrase, step, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{step}.txt").read_text(encoding="utf8"), line


def test_by_hand():
    assert 32 * 128 + 128 == 4224 and 4224 + 16 * 8 * (128 + 128) == 36_992
    assert round(98.5 - 13.6, 1) == 84.9 and round(97.6 - 55.8, 1) == 41.8
    assert round(50.5 - 10.2, 1) == 40.3 and round(37.9 - 26.7, 1) == 11.2
    assert round(29.4 - 19.8, 1) == 9.6 and (1024 // 16) ** 2 == 4096
    for phrase in ("84.9 points on colour", "41.8 on size", "40.3 on \\emph{where}"):
        assert phrase in TEX


def test_charts():
    blind = {r["kind"]: r for r in csv.DictReader(open(FIG / "blind.csv", encoding="utf8"))}
    assert blind["colour"]["image"] == "98.5" and blind["colour"]["blank"] == "13.6"
    assert blind["exists"]["image"] == blind["exists"]["blank"] == "94.2"
    order = {r["measure"]: r for r in csv.DictReader(open(FIG / "order.csv", encoding="utf8"))}
    assert (order["suite"]["before"], order["suite"]["stage2"], order["suite"]["full"]) == (
        "0.81", "0.44", "0.49")
    assert order["long rule"]["stage2"] == "0.66" and order["rule3"]["full"] == "0.60"
