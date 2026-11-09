"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output.
Measured steps (steps/MEASURED.txt) are checked for what does not depend on the machine only."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/inference/03-quantisation.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("its step is 0.00549 against 0.00709", "s01_one_number", "scale 0.005490, zero 91"),
    ("its step is 0.00549 against 0.00709", "s01_one_number", "symmetric:  scale 0.007087"),
    ("At 8 bits the matrix uses 227 of its 255 levels", "s02_tensor", "8 bits: 227 levels used, relative error 0.0090"),
    ("At 2 bits there are three levels", "s02_tensor", "2 bits:   3 levels used"),
    ("Eight bits change the loss by 0.0006 nats per token", "s03_sweep", "8  2.4273  +0.0006  957,548"),
    ("At 4 bits the loss rises by 0.38", "s03_sweep", "4  2.8071  +0.3805"),
    ("At 2 bits it is 6.44 nats", "s03_sweep", "2  6.4449"),
    ("One weight 11 standard deviations out leaves the others 12 levels", "s04_outlier", "= 11.0 standard deviations"),
    ("the total error falls from 0.33 to 0.19", "s04_outlier", "levels used  15, relative error 0.1855"),
    ("4 bits per row cost 0.089, against 0.066 for 5 bits per tensor", "s05_per_channel",
     "4  2.8071 +0.3805  2.5157 +0.0890"),
    ("3 bits per row cost 0.64, against 0.38 for 4 per tensor and 2.24 for 3", "s05_per_channel",
     "3  4.6639 +2.2372  3.0630 +0.6363"),
    ("for 23\\,060 more bytes", "s05_per_channel", "511,616"),
    ("the sum at 4 bits is 0.084", "s08_which_layers", "token           67,584  +0.0238"),
    ("Per row the same 2 bits cost 0.90 instead of 3.32", "s08_which_layers", "+0.9014"),
    ("The loss is 5.75", "s08_which_layers", "head at 2 bits, one scale per tensor: loss 5.7512"),
    ("fragments of frequent words with no spaces", "s08_which_layers", "greedy: 'endmentmentmentalseeventmentuse}our"),
    ("The input runs from $-0.17$ to 8.42", "s06_activations", "calibrated range of the input: -0.170 to 8.421"),
    ("the loss is the same to four decimals", "s06_activations", "loss 2.4267 with float inputs, 2.4267 with 8-bit"),
    ("Good calibration costs 0.001", "s07_bad_calibration", "head input  -8.64 to  8.12, loss 2.4278"),
    ("one token 0.061", "s07_bad_calibration", "one token                   head input  -5.59 to  3.85, loss 2.4877"),
    ("One sentence costs ten times as much", "s07_bad_calibration", "loss 2.4365"),
    ("Its sums reach 104\\,797", "s09_int_matmul", "largest |sum| 104,797"),
    ("could reach 2\\,064\\,512", "s09_int_matmul", "= 2,064,512"),
    ("within 0.6\\,\\% of the float one", "s09_int_matmul", "relative error 0.0061"),
    ("it loses 0.004 nats", "s10_torch_dynamic", "int8 dynamic  loss 2.4304"),
    ("names version 2.10 for the removal", "s10_torch_dynamic", "deprecated and will be removed in 2.10."),
    ("The 16-bit sums are wrong in 315 of 512 rows", "s12_cpp_int8", "int16 sums wrong in 315 of 512 rows"),
    ("Row 0's sum, 25\\,802, fits in 16 bits", "s12_cpp_int8", "row 0: int32 sum 25802, int16 sum 25802"),
    ("The largest true sum here is 204\\,625", "s12_cpp_int8", "largest |sum| 204625"),
    ("its weights are 64~KB instead of 256~KB", "s12_cpp_int8", "float32 262144, int8 65536"),
    ("Eight bits cost nothing measurable for 28\\,\\% of the bytes", "s14_quant_kv", "8  2.4267  1,152"),
    ("4 bits cost 0.009 for 16\\,\\%", "s14_quant_kv", "4  2.4354  640"),
    ("3 bits 0.053", "s14_quant_kv", "3  2.4796  512"),
    ("per tensor it already loses 0.21 at 5 bits, where BASE loses 0.07", "s15_second_model", "+0.2071"),
    ("a fifth of the parameters", "s15_second_model", "small: 171,264 parameters"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def numbers(step, pattern):
    return [float(x) for x in re.findall(pattern, (OUT / f"{step}.txt").read_text())]


def test_the_measured_steps_say_what_the_prose_says():
    float_ms, int8_ms = numbers("s10_torch_dynamic", r"loss \d\.\d+, (\d+\.\d+) ms/token")
    assert int8_ms > float_ms  # "slower than float32, in every run we made"
    ratios = numbers("s11_why_slower", r"(\d+\.\d+)\n")
    assert ratios[0] > 2 and ratios[2] < 0.5  # "more than twice as long"; "less than half the time"
    flags = numbers("s13_flags", r"ratio (\d+\.\d+)")
    assert 0.7 < flags[0] < 1.4 and flags[1] > 3 and flags[2] < 1  # "about the same"; "about four times"; float wins


def test_the_kv_cache_sizes_are_arithmetic():
    assert 2 * 4 * 128 * 4 == 4_096 and 2 * 4 * (128 + 4 * 4) == 1_152 and 2 * 4 * (64 + 16) == 640
    assert round(1_152 / 4_096, 2) == 0.28 and round(640 / 4_096, 2) == 0.16
