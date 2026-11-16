"""Each number the chapter quotes appears in the step output or the figure data it came from."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
STRIP = r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}"
TEX = " ".join(re.sub(STRIP, r"\1", (ROOT / f"parts/vision-robotics-science/{HERE.name}.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"
FIG = ROOT / "figdata/vision-robotics-science" / HERE.name
CLAIMS = [
    ("the red circle has 21\\,\\% of its pixels hidden", "s01_scenes", "circle red box [26, 40, 37, 51] hidden 0.21"),
    ("box sides go from 1 to 25 pixels, with a median of 15", "s01_scenes", "box sides from 1 to 25 pixels, median 15"),
    ("The mean overlap with the true box is 0.716, and 92\\,\\%", "s02_one_box", "mean IoU 0.716; above 0.5 for 92% of the images"),
    ("Mean overlap 0.096 with the requested object and 0.199 with the nearer", "s03_two_boxes",
     "mean IoU with the first object 0.096, with the nearer 0.199; above 0.5 for 8% of the images"),
    ("9.8 pixels from the centre of the mean box and 16.9 from", "s03_two_boxes", "centre of the mean box: 9.8 pixels"),
    ("9.8 pixels from the centre of the mean box and 16.9 from", "s03_two_boxes", "centre of the first object: 16.9 pixels"),
    ("a $5 \\times 5$ box inside a $10 \\times 10$ one has 0.25", "s04_iou", "nested: by hand 0.2500, vectorised 0.2500"),
    ("a box shifted by half its width, 0.3333", "s04_iou", "half shifted: by hand 0.3333"),
    ("of which 10.6\\,\\% overlap", "s04_iou", "largest difference 0.0e+00; 10.6% of the pairs overlap"),
    ("1\\,553 of the 10\\,000 boxes are inside out", "s05_flipped", "1553 of 10000 boxes have x1 < x0 or y1 < y0"),
    ("one of them has IoU $-0.0$ with itself", "s05_flipped", "has IoU -0.0 with itself"),
    ("NMS keeps all ten copies of it where it keeps one", "s05_flipped", "NMS at 0.5 keeps 10 of 10 copies of it, 1 of 10 copies of the truth"),
    ("The small ranking's AP is 0.6667", "s06_ap", "AP 0.6667"),
    ("The simulated detector's mAP is 0.6904, by both implementations", "s06_ap", "mAP 0.6904, lab.detection.mean_ap 0.6904"),
    ("at an IoU threshold of 0.75 it falls to 0.1786, at 0.9 to 0.0010", "s06_ap", "mAP at IoU 0.75: 0.1786"),
    ("at an IoU threshold of 0.75 it falls to 0.1786, at 0.9 to 0.0010", "s06_ap", "mAP at IoU 0.9: 0.0010"),
    ("over the thresholds 0.50 to 0.95 is 0.2944", "s06_ap", "0.95: 0.2944"),
    ("The small ranking's AP becomes 1.1389, and its recall reaches 1.333", "s07_double_match", "rank 6: recall 1.333"),
    ("The small ranking's AP becomes 1.1389", "s07_double_match", "AP 1.1389"),
    ("The simulated detector scores 0.9391 instead of 0.6904", "s07_double_match", "mAP 0.9391; with the matching fixed 0.6904"),
    ("scores 2.8172 instead of 0.2379", "s07_double_match", "every box three times: mAP 2.8172; fixed 0.2379"),
    ("3.33 anchors per image are positive, 185.0 negative and 3.65 ignored", "s08_anchors",
     "per image 3.33 positive, 185.0 negative, 3.65 ignored"),
    ("1\\,430 of the 4\\,936 objects, with a median side of 11 pixels", "s08_anchors", "1430 of 4936 objects with no anchor, median side 11"),
    ("4.04 positives per image and 4 objects without one", "s08_anchors", "4 of 4936 objects with no anchor"),
    ("4.04 positives per image and 4 objects without one", "s08_anchors", "per image 4.04 positive"),
    ("The objectness loss falls from 1.919 to 0.627 and the class loss from 1.232 to 0.399", "s09_one_stage", "250 1.919 1.232 0.227 0.130"),
    ("The objectness loss falls from 1.919 to 0.627 and the class loss from 1.232 to 0.399", "s09_one_stage", "2000 0.627 0.399 0.161 0.724"),
    ("Exactly one positive anchor per image, always anchor 0", "s10_big_anchors", "1.00 positive anchors per image"),
    ("The objectness loss falls to 0.004", "s10_big_anchors", "2000 0.004 1.383 0.535 0.000"),
    ("between 0.002 and 0.034", "s10_big_anchors", "best IoUs [0.0061 0.0022 0.0323 0.0198]"),
    ("between 0.002 and 0.034", "s10_big_anchors", "best IoUs [0.0337]"),
    ("8.0 boxes per image score above 0.05 and 3.6 above 0.5, for 2.47 objects per image", "s11_no_nms",
     "above score 0.05: 8.0; above 0.5: 3.6; true objects per image 2.47"),
    ("Each object has 1.41 confident boxes on it on average and up to 6", "s11_no_nms", "mean 1.41, most 6"),
    ("only 45.2\\,\\% of the confident boxes", "s11_no_nms", "precision of the boxes above 0.5: 0.452"),
    ("mAP 0.504 without NMS, 0.724 with it", "s11_no_nms", "mAP without NMS 0.504; with NMS at 0.5 0.724"),
    ("the recall of the 35 overlapping objects is 0.743 at a threshold of 0.3, 0.829 at 0.5 and 0.914 at 0.7", "s12_nms",
     "crowded: 35 objects overlap another at IoU above 0.3"),
    ("0.743 at a threshold of 0.3, 0.829 at 0.5 and 0.914 at 0.7", "s12_nms", "on those objects 0.743, mAP 0.705"),
    ("0.743 at a threshold of 0.3, 0.829 at 0.5 and 0.914 at 0.7", "s12_nms", "on those objects 0.914, mAP 0.659"),
    ("cross-entropy reaches mAP 0.717 to 0.744 (median 0.724)", "s13_focal", "lowest 0.717, median 0.724, highest 0.744"),
    ("the focal loss 0.805 to 0.864 (median 0.813)", "s13_focal", "lowest 0.805, median 0.813, highest 0.864"),
    ("After 1\\,000 steps the medians are 0.531 and 0.665", "s13_focal", "median at 1,000 steps 0.531"),
    ("After 1\\,000 steps the medians are 0.531 and 0.665", "s13_focal", "median at 1,000 steps 0.665"),
    ("56.4\\,\\% of the training proposals are objects; 95.4\\,\\%", "s14_two_stage", "0.564 of 20000 training proposals are objects"),
    ("95.4\\,\\% of the held-out objects have a proposal", "s14_two_stage", "IoU >= 0.5: 0.954"),
    ("mAP 0.724 for the one-stage detector, 0.897 with the second stage", "s14_two_stage", "mAP one stage 0.724; two stages 0.897"),
    ("of total cost 1.03; a greedy pass, each row taking its cheapest free column, pays 2.21", "s15_hungarian",
     "Hungarian: columns [2, 3, 1, 4, 0], total 1.03"),
    ("pays 2.21", "s15_hungarian", "total 2.21"),
    ("with IoUs of 0.761, 0.808 and 0.820", "s15_hungarian", "IoUs [0.761, 0.808, 0.82]"),
    ("The set detector's mAP is 0.603 after 2\\,000 steps", "s16_set_detector", "2000 0.894 0.603 0.724 0.813"),
    ("between 0.720 and 0.773 from 4\\,000 on, and 0.744 at the end", "s16_set_detector", "4000 0.331 0.720"),
    ("between 0.720 and 0.773 from 4\\,000 on, and 0.744 at the end", "s16_set_detector", "18000 0.116 0.773"),
    ("end at 0.830 with cross-entropy and 0.845 with the focal loss", "s16_set_detector", "10000 0.158 0.749 0.830 0.845"),
    ("NMS lowers the set detector's mAP from 0.744 to 0.725", "s16_set_detector", "mAP without NMS 0.744; with NMS at 0.5 0.725"),
    ("two say ``no object'' with probability 0.98 and 1.00", "s16_set_detector",
     "query 5: no object p = 0.98 box centre (42.4, 50.3)"),
    ("two say ``no object'' with probability 0.98 and 1.00", "s16_set_detector",
     "query 7: square p = 1.00 box centre (41.8, 51.5)"),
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


def test_anchor_figure_caption():
    rows = table("anchors.csv")
    assert len(rows) == 4 and "the four anchors that the assignment" in TEX
    for r in rows:
        w = float(r["x1"]) - float(r["x0"])
        assert w in (10.0, 16.0, 24.0)


def test_iou_figure_arithmetic():
    from lab.detection import iou
    assert round(iou([0, 0, 6, 4], [3, 1.5, 9, 5.5])[0, 0], 3) == 0.185 and "IoU $= 7.5 / 40.5 = 0.185$" in TEX
    assert round(iou([0, 0, 60, 40], [3, 1.5, 63, 41.5])[0, 0], 2) == 0.84 and "an IoU of 0.84" in TEX


def test_curve_caption():
    def at(name, recall):
        return next(float(r["precision"]) for r in table(f"pr_{name}.csv") if float(r["recall"]) >= recall)
    assert [round(at(n, 0.7), 2) for n in ("ce", "focal", "set")] == [0.79, 0.89, 0.81]
    assert "precision is about 0.79 with cross-entropy, 0.89 with the focal loss and 0.81" in TEX
    assert round(float(table("pr_focal.csv")[-1]["recall"]), 2) == 0.87 and "highest recall, 0.87." in TEX
    curves = {n: {int(float(r["step"])): float(r["map"]) for r in table(f"map_{n}.csv")} for n in ("ce", "focal", "set")}
    shared = set(curves["set"]) & set(curves["ce"])
    assert all(curves["set"][k] < min(curves["ce"][k], curves["focal"][k]) for k in shared)
    assert max(curves["set"].values()) < min(curves["ce"][10000], curves["focal"][10000])
