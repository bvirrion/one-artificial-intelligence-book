"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output.

Timings are recaptured on a quiet machine, so for the measured steps only their structure and their counts are checked,
and the prose gives them as ranges.
"""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/language-models/12-resource-accounting.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("942\\,848 for the base model", "s01_hand", "base: by hand 942,848  numel 942,848  lab.accounting 942,848"),
    ("The masks add 65\\,536 values", "s01_hand", "parameters and buffers: 1,008,384, 65,536 more"),
    ("At $d = 32$, the token table and head hold 38\\,\\%", "s02_components", "   32       88,256       38.3%"),
    ("at $d = 1\\,024$, 2\\,\\%", "s02_components", " 1024   51,582,976        2.1%      32.5%         65.1%"),
    ("the base model, at $d = 128$, still has 14\\,\\% there", "s02_components", "  128      942,848       14.3%"),
    ("255 million FLOPs for one sequence of 128 tokens, 1.99 million per token", "s03_flops", "total                 255,000,576"),
    ("The feed-forward networks take 53\\,\\%, the projections 26\\,\\%, the $T^2$ products 13\\,\\%, the head 7\\,\\%",
     "s03_flops", "head                   17,301,504   6.8%"),
    ("$2P = 1.89$ million", "s03_flops", "2 x all parameters = 1,885,696"),
    ("Kaplan's rule, 1.70 million", "s03_flops", "2N + 2 N_layers T d = 1,703,936"),
    ("252\\,182\\,528 FLOPs by both counts, exactly", "s04_counter", "our matrix products         252,182,528  equal: True"),
    ("1.1\\,\\% of the total", "s04_counter", "our elementwise operations  2,818,048  (1.1% of 255,000,576)"),
    ("forward and backward are exactly three forwards", "s05_backward", "ratio 3.000"),
    ("3.77 MB of parameters", "s08_memory", "parameters              3,771,392    3,771,392"),
    ("57.7 MB predicted, 45.3 MB kept", "s08_memory", "activations            57,737,216   45,302,788"),
    ("0.07 and 0.44 GiB predicted", "s09_oom", "B= 64: predicted   0.44 GiB"),
    ("3.46 GiB predicted at $B = 512$", "s09_oom", "B=512: predicted   3.46 GiB"),
    ("tens of megabytes", "s09_oom", "RuntimeError: DefaultCPUAllocator: can't allocate memory"),
    ("at $d = 512$ and $T = 2\\,048$ they are 87\\,\\% of the activations", "s10_intensity",
     "d=512, T=2048: parameters 56,766,464 bytes, activations 2,462,187,520, of which attention weights 87%"),
    ("The hooks count 109 million, the counter 252 million: a ratio of 2.307", "s11_flops_vs_macs",
     "ratio 2.307; as FLOPs the hooks count 218,628,096, missing 33,554,432 (13.3%)"),
    ("are 13\\,\\% of the FLOPs", "s11_flops_vs_macs", "(13.3%)"),
    ("124\\,439\\,808, 354\\,823\\,168, 774\\,030\\,080 and 1\\,557\\,611\\,200 parameters", "s13_scale_up",
     "1,557,611,200"),
    ("Untied, the smallest model would have 163 million", "s13_scale_up", "124,439,808         163,037,184"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_the_activation_overcount_is_explained():
    out = (OUT / "s08_memory.txt").read_text(encoding="utf8")
    assert "4 x (32, 128, 128)" in out
    gap = 57_737_216 - 45_302_788
    scores, residuals = 4 * 4 * 8 * 4 * 128 * 128, 4 * 4 * 2 * 8 * 128 * 128
    assert round(gap / 1e6, 1) == 12.4 and round(scores / 1e6, 1) == 8.4 and round(residuals / 1e6, 1) == 4.2
    assert round((scores + residuals) / 1e6, 1) == 12.6 and round(57_737_216 / 45_302_788 - 1, 2) == 0.27
    assert "27\\,\\% above what autograd keeps, 12.4 MB too many" in TEX


def test_measured_steps_print_their_structure_and_the_prose_gives_ranges():
    rate = (OUT / "s06_rate.txt").read_text(encoding="utf8")
    trials = re.findall(r"laptop, trial \d: ([\d.]+) ms per step .* ([\d.]+) GFLOP/s", rate)
    assert len(trials) == 5
    assert "about 21 to 25 ms per step, 12 to 15 GFLOP/s" in TEX and "differ by about 15\\,\\%" in TEX
    predict = (OUT / "s07_predict.txt").read_text(encoding="utf8")
    ratios = [float(r) for r in re.findall(r"\s(\d\.\d\d)\n", predict)]
    assert len(ratios) == 5 and all(r < 1 for r in ratios) and ratios[-1] < ratios[0]
    assert "Every point is below the diagonal" in TEX
    budget = (OUT / "s12_budget.txt").read_text(encoding="utf8")
    minutes = [float(m) for m in re.findall(r"[\d,]+\s+([\d.]+)\s+\d+\n", budget)]
    assert len(minutes) == 6 and minutes[0] < minutes[1] < minutes[2]
    assert "steps of the base configuration in 20 minutes:" in budget
    assert "about twenty minutes for 11\\,000 steps" in TEX and "Memory is under 200 MiB" in TEX
    backward = (OUT / "s05_backward.txt").read_text(encoding="utf8")
    assert "forward 2,017,460,224  forward and backward 6,052,380,672  ratio 3.000" in backward
