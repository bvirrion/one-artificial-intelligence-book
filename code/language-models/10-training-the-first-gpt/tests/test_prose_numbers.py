"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/language-models/10-training-the-first-gpt.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("the training loss falls from 6.24 to 0.04", "s07_no_shift", "step   100  train  0.04  val 10.15"),
    ("263\\,478 tokens, 237\\,130 to train on", "s01_windows", "263478 tokens: 237130 to train on"),
    ("a loss of 6.2453", "s04_loss", "rows 128, loss 6.2453"),
    ("6.2453 against $\\ln 512 = 6.2383$", "s05_first_loss", "untrained loss 6.2453, ln 512 = 6.2383"),
    ("the loss is 24.9 on the batch", "s05_first_loss", "with head weights of size 1: 24.9068"),
    ("the test fails at 23.8", "s05_first_loss", "first loss 23.796"),
    ("3.15 on validation after 3\\,000 steps", "s06_loop", "step  3000  train  3.10  val  3.15"),
    ("bit for bit", "s06_loop", "same weights as lab.trainer.train after 50 steps: True"),
    ("Validation rises to 10.15", "s07_no_shift", "val 10.15"),
    ("at a loss of 0.028 on $x \\to x$", "s08_shift_test", "loss 0.028 on x -> x"),
    ("From 6.250 to 0.009 in 300 steps", "s09_overfit", "step 300  loss on one batch 0.009"),
    ("Five random draws spread over 0.032", "s10_evaluate", "spread 0.032"),
    ("the fixed windows give 3.146 twice", "s10_evaluate", "twice: 3.146 3.146"),
    ("every window of validation gives 3.153", "s10_evaluate", "every window of validation: 3.153"),
    ("Position 0 scores 4.08 and position 31 3.08", "s11_last_position", "position 0: 4.08, position 31: 3.08"),
    ("The log's last-position column said 3.28", "s11_last_position", "val, last position  3.28"),
    ("At 0.3 the loss stops at 5.3", "s12_lr", "3e-01               6.25  5.51  5.29  5.29"),
    ("still falling at 1\\,000 steps, 0.14 behind", "s12_lr", "3.88  3.80  3.74"),
    ("training goes on falling, to 2.75", "s13_gap", "epochs  25.9  train windows  2.75  val  3.05"),
    ("to 22 by step 1\\,000 and to 109 by step 3\\,000", "s14_zero_grad", "step  3000  train 108.90"),
    ("rows 32 to 63 move by 0.0012 at most", "s15_default_block", "rows 32-63 0.0012"),
    ("by up to 0.26", "s15_default_block", "rows 32-63 0.2575"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"
