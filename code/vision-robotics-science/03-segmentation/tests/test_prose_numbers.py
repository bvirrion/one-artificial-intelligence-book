"""Each number the chapter quotes appears in the step output or the figure data it came from."""
import csv
import re
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
STRIP = r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}"
TEX = " ".join(re.sub(STRIP, r"\1", (ROOT / f"parts/vision-robotics-science/{HERE.name}.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"
FIG = ROOT / "figdata/vision-robotics-science" / HERE.name
CLAIMS = [
    ("89.4\\,\\% of the pixels are background", "s01_masks", "share of pixels: 0.894 0.032 0.031 0.019 0.024"),
    ("``Background'' everywhere has a pixel accuracy of 0.898; the colour network 0.927", "s02_per_pixel",
     "all background: pixel accuracy 0.898, mean IoU 0.180"),
    ("Their mean IoUs are 0.180 and 0.267", "s02_per_pixel", "colour of the pixel: pixel accuracy 0.927, mean IoU 0.267"),
    ("0.996 for the background and 0.29, 0.005, 0.0 and 0.043", "s02_per_pixel", "[0.996, 0.29, 0.005, 0.0, 0.043]"),
    ("The mean IoU rises from 0.420 to 0.714; pixel accuracy 0.966", "s03_fcn", " 500 0.210 0.420"),
    ("The mean IoU rises from 0.420 to 0.714; pixel accuracy 0.966", "s03_fcn", "pixel accuracy 0.966, mean IoU 0.714"),
    ("IoU 0.97 on the background and 0.59 to 0.69 on the shapes", "s03_fcn", "[0.971, 0.66, 0.692, 0.655, 0.591]"),
    ("boundary error 0.58 pixels, mean IoU 0.866", "s04_boundary", "truth moved 1 pixel: boundary error 0.58 pixels, mean IoU 0.866"),
    ("The truth at $1/8$ and back: 1.80 and 0.691", "s04_boundary", "boundary error 1.80 pixels, mean IoU 0.691"),
    ("The FCN: 0.98 and 0.714", "s04_boundary", "FCN: boundary error 0.98 pixels, mean IoU 0.714"),
    ("Kernel 16, stride 8: every inner pixel receives 4 stamps", "s05_transposed", "kernel 16, stride 8: contributions per pixel from 4 to 4"),
    ("Kernel 12, stride 8: between 1 and 4", "s05_transposed", "kernel 12, stride 8: contributions per pixel from 1 to 4"),
    ("Kernel 3, stride 2: between 1 and 4", "s05_transposed", "kernel 3, stride 2: contributions per pixel from 1 to 4"),
    ("values from $-0.31$ to $+0.44$", "s05_transposed", "+0.44 -0.31 +0.44 -0.31"),
    ("FCN: mean IoU 0.714, boundary error 0.98. U-Net: 0.894 and 0.22", "s06_unet",
     "unet: mean IoU 0.894, boundary error 0.22, per class [0.994, 0.877, 0.893, 0.869, 0.838]"),
    ("The held-out pixels are 89.8\\,\\% background and 2.0 to 2.9\\,\\%", "s07_dice", "[0.898, 0.029, 0.029, 0.02, 0.023]"),
    ("With Dice: 0.895 and 0.20; the triangle, the smallest class, goes from 0.869 to 0.887 and the cross from 0.838 to 0.832",
     "s07_dice", "dice: mean IoU 0.895, boundary error 0.20, per class [0.995, 0.873, 0.889, 0.887, 0.832]"),
    ("Apart: circle IoU 0.953, two regions in 466 of the 490 scenes", "s08_touching",
     "apart: 490 scenes; circle IoU 0.953; scenes with 0, 1, 2, 3 regions: [0, 24, 466, 0]"),
    ("Touching: circle IoU 0.890, one region in all 490", "s08_touching",
     "touching: 490 scenes; circle IoU 0.890; scenes with 0, 1, 2, 3 regions: [0, 490, 0, 0]"),
    ("Apart: two instances in 437 of the 490 scenes, and a median IoU per circle of 0.981", "s09_instances",
     "apart: 490 scenes; median IoU per circle 0.981; scenes with 0, 1, 2, 3 instances: [1, 43, 437, 9]"),
    ("Touching: two instances in 246 scenes, one in 158 and three in 77; median IoU per circle 0.817", "s09_instances",
     "touching: 490 scenes; median IoU per circle 0.817; scenes with 0, 1, 2, 3 instances: [0, 158, 246, 77]"),
    ("Mask AP 0.842 at IoU 0.5 and 0.759 at 0.75", "s10_mask_ap", "mask AP at IoU 0.75: 0.759"),
    ("the circle loses least, 0.82 to 0.796", "s10_mask_ap", "mask AP at IoU 0.5: 0.842; per class {'circle': 0.82, 'square': 0.846, 'triangle': 0.845, 'cross': 0.855}"),
    ("0.845 to 0.73 and 0.855 to 0.736", "s10_mask_ap", "{'circle': 0.796, 'square': 0.773, 'triangle': 0.73, 'cross': 0.736}"),
    ("the median mean IoU is 0.884 on the test split and 0.808 on fresh scenes", "s13_leak", "median mean IoU: test split 0.884, fresh scenes 0.808"),
    ("higher by $+0.015$ to $+0.081$, median $+0.067$", "s13_leak", "test minus fresh, lowest / median / highest: +0.015 / +0.067 / +0.081"),
    ("0.823 against 0.809, higher by $+0.003$ to $+0.034$, median $+0.014$", "s13_leak",
     "split by scenes: 0% of test crops come from a training scene median mean IoU: test split 0.823, fresh scenes 0.809 test minus fresh, lowest / median / highest: +0.003 / +0.014 / +0.034"),
    ("rises from 0.348 at step 500 to 0.711 at step 3\\,000", "s11_prompted", "500 0.094 0.348"),
    ("rises from 0.348 at step 500 to 0.711 at step 3\\,000", "s11_prompted", "3000 0.109 0.711"),
    ("the square gets an IoU of 0.951; the triangle 0.556 and the cross 0.567", "s11_prompted",
     "object 2 (square), point [24, 28]: 213 pixels painted for 224, IoU 0.951"),
    ("and the circle 0.214, with 355 pixels painted for 76", "s11_prompted",
     "object 0 (circle), point [31, 45]: 355 pixels painted for 76, IoU 0.214"),
    ("333 prompts fall on held-out objects that touch another", "s12_ambiguous", "333 prompts on objects that touch another"),
    ("scores an IoU of 0.487 against the object and 0.725 against the group, with a mean probability of 0.55", "s12_ambiguous",
     "1 out, mask 0: IoU, object 0.487, group 0.725; mean probability on the neighbours 0.55"),
    ("mask 1 puts 0.90 on the neighbours and scores 0.805 against the group", "s12_ambiguous",
     "3 out, mask 1: IoU, object 0.388, group 0.805; mean probability on the neighbours 0.90"),
    ("the best of the three scores 0.541 against the object and 0.852 against the group", "s12_ambiguous",
     "3 out: best mask's IoU, object 0.541, group 0.852"),
    ("mask 0 is too small (0.276 against the object)", "s12_ambiguous",
     "3 out, mask 0: IoU, object 0.276, group 0.219; mean probability on the neighbours 0.20"),
]


def output(name):
    return " ".join((OUT / f"{name}.txt").read_text(encoding="utf8").split())


@pytest.mark.parametrize(("claim", "step", "evidence"), CLAIMS)
def test_claim_in_output(claim, step, evidence):
    assert claim in TEX, claim
    assert evidence in output(step), evidence


def table(name):
    with open(FIG / name, encoding="utf8") as f:
        return list(csv.DictReader(f))


def test_network_sizes_and_shift_cost():
    sys.path.insert(0, str(HERE / "steps"))
    import segnets
    sizes = [sum(p.numel() for p in segnets.NETS[n]().parameters()) for n in ("unet", "fcn")]
    assert sizes == [23989, 23749] and "23\\,989 against 23\\,749" in TEX
    import prompted
    sizes = [sum(p.numel() for p in prompted.Prompted(outputs=k).parameters()) for k in (1, 3)]
    assert sizes == [41825, 41889] and "41\\,825 weights (41\\,889 with three outputs)" in TEX
    assert round(1 - 0.866, 2) == 0.13 and "costs 13\\,\\% of the mean IoU" in TEX


def test_prompt_figure_scores():
    scores = [float(r["predicted_iou"]) for r in table("prompt.csv")]
    assert [round(v, 2) for v in scores] == [0.28, 0.74, 0.80]
    assert "The model's own estimates of their IoU are 0.28, 0.74 and 0.80" in TEX
