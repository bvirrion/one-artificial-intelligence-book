"""Each number the prose quotes from a run: the phrase is in the text, and the number is in the output."""
import math
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/deep-learning/12-learning-rate-schedules.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
OUT = HERE / "outputs"


def out(step):
    return (OUT / f"{step}.txt").read_text(encoding="utf8")


CLAIMS = [
    ("By batch 10 the learning rate is 0", "s12_per_batch", "step  10  intended lr 0.1000  used lr 0.0000"),
    ("flat at 1.640 after the first epoch", "s12_per_batch", "1.663 1.640 1.640 1.640  test 0.550"),
    ("the test score is 55\\,\\% against 85\\,\\%", "s12_per_batch", "0.342 0.272  test 0.846"),
    ("costs 7 or 45 points", "s01_constant", "test 0.765"),
    ("costs 7 or 45 points", "s01_constant", "test 0.836"),
    ("costs 7 or 45 points", "s01_constant", "test 0.388"),
    ("its loss rises", "s01_constant", "1.248 1.609 1.716 1.608"),
    ("explodes above 1", "s02_range_test", "lr  1.19e+00  smoothed loss 2.645"),
    ("bottoms out between 0.1 and 0.4", "s02_range_test", "lr  1.43e-01  smoothed loss 0.934"),
    ("at 0.022 and 0.020, and reach 84.6 and 84.4", "s03_read", "steepest 0.022         loss at epochs 1 4 7 10: 0.923"),
    ("at 0.022 and 0.020, and reach 84.6 and 84.4", "s03_read", "lowest / 10 0.020      loss at epochs 1 4 7 10: 0.937 0.444 0.378 0.338  test 0.844"),
    ("The lowest point, 0.203, gives 64\\,\\%", "s03_read", "0.982 0.748 0.788 0.836  test 0.638"),
    ("better than both, at 84.9\\,\\%", "s04_step_decay", "step decay from 0.1    loss at epochs 1 4 7 10: 0.820 0.391 0.310 0.284  test 0.849"),
    ("0.1 held constant is worse than 0.03", "s04_step_decay", "0.478 0.438 0.398  test 0.817"),
    ("agree to $10^{-16}$", "s05_cosine", "largest difference 1.0e-16"),
    ("Cosine reaches 85.2\\,\\%", "s05_cosine", "0.270  test 0.852"),
    ("Cosine leads by 1.1 points over constant", "s06_compare", "constant 0.03        test 0.8404 +- 0.0044"),
    ("Cosine leads by 1.1 points over constant", "s06_compare", "cosine from 0.1      test 0.8511 +- 0.0009"),
    ("Step 0 uses $0.1/157$", "s07_warmup_cosine", "step    0  lr 0.00064"),
    ("losses of 19 to 397", "s08_warmup", "worst loss in epoch 1    19.15"),
    ("losses of 19 to 397", "s08_warmup", "worst loss in epoch 1   396.65"),
    ("under 3.3", "s08_warmup", "worst loss in epoch 1     3.28"),
    ("between 85.0 and 85.8\\,\\%", "s09_warmup_bn", "test 0.850"),
    ("between 85.0 and 85.8\\,\\%", "s09_warmup_bn", "test 0.858"),
    ("match cosine, at 85.0 and 85.4\\,\\%", "s10_cycles", "0.284  test 0.850"),
    ("match cosine, at 85.0 and 85.4\\,\\%", "s10_cycles", "one cycle to 0.1 (area 79) loss at epochs 1 4 7 10: 1.109 0.520 0.379 0.272  test 0.854"),
    ("One cycle to 0.3 reaches 78.3\\,\\%", "s10_cycles", "one cycle to 0.3 (area 238)"),
    ("costs 0.7 points", "s11_budget", "5 epochs                 area   39.3  last lr 0.0000  last loss 0.333  test 0.845"),
    ("stops it at a rate of 0.05, and it scores 81.0\\,\\% against 84.5\\,\\%", "s11_budget", "last lr 0.0501  last loss 0.398  test 0.810"),
    ("The run still learns, slowly, to 73\\,\\%", "s13_forgot_step", "0.00064 0.00064 0.00064 0.00064  test 0.731"),
    ("0.00127 at step 0, where the plan said 0.00064", "s14_order", "lr used at steps 0, 1, 157, 1569: 0.00127"),
    ("PyTorch warns once", "s14_order", "UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in out(step), printed


def test_derived_numbers():
    assert "1\\,560 batches left" in TEX and 1570 - 10 == 1560
    assert "the area of the run is 0.6 instead of 94" in TEX
    assert "changes a layer's weights by 9.5\\,\\% in one step" in TEX
    assert "1\\,568 in all" in TEX and 224 + 448 + 896 == 1568
    assert "224.3, 448.6 and 897.1 steps" in TEX and round(1570 / 7, 1) == 224.3 and round(4 * 1570 / 7, 1) == 897.1


@pytest.mark.reference
def test_whole_cycle_restarts_score_80_6():
    """The prose: whole cycles of 224, 448 and 896 steps restart at 0.1 for the last two steps and score 80.6 %."""
    import runpy

    assert "it scored 80.6\\,\\%" in TEX
    module = runpy.run_path(str(HERE / "steps/s01_constant.py"), run_name="not_main")

    def sgdr(step, lr=0.1, first=224):
        length = first
        while step >= length:
            step, length = step - length, 2 * length
        return 0.5 * lr * (1 + math.cos(math.pi * step / length))

    _, accuracy = module["train"](sgdr)
    assert round(accuracy, 3) == 0.806
