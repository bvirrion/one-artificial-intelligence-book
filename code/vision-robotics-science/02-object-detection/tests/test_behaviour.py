"""IoU, AP, anchors, offsets, the focal loss, the network's output order, RoI sampling and the set
loss, each against the broken version it must reject."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from lab.detection import iou, nms

HERE = Path(__file__).resolve().parents[1]
STEPS = HERE / "steps"
sys.path.insert(0, str(STEPS))

import detector  # noqa: E402
import detr  # noqa: E402


def load(step, edits=(), start=None, cut=None, names=None):
    text = (STEPS / step).read_text(encoding="utf8")
    for old, new in edits:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    if start is not None:
        text = text[text.index(start):]
    if cut is not None:
        text = text[:text.index(cut)]
    names = dict(names or {})
    exec(text, names)
    return names


def boxes(rng, n):
    lo = rng.uniform(0, 50, (n, 2))
    return np.concatenate([lo, lo + rng.uniform(1, 15, (n, 2))], 1)


def test_iou_by_hand_matches_and_the_unclamped_one_does_not():
    good = load("s04_iou.py", cut="\nsq = ")["iou_by_hand"]
    bad = load("s04_iou.py", edits=[("    inter = max(w, 0) * max(h, 0)", "    inter = w * h")],
               cut="\nsq = ")["iou_by_hand"]
    rng = np.random.default_rng(0)
    a, b = boxes(rng, 50), boxes(rng, 50)
    m = iou(a, b)
    assert np.allclose([[good(p, q) for q in b] for p in a], m)
    assert bad([0, 0, 10, 10], [20, 20, 30, 30]) > 0      # disjoint, yet overlapping: the bug


def test_inside_out_boxes_escape_iou_and_nms():
    f = load("s04_iou.py", cut="\nsq = ")["iou_by_hand"]
    flipped = np.array([38.4, 34.5, 42.9, 30.3])
    assert f(flipped, flipped) <= 0 and iou(flipped, flipped)[0, 0] == 0
    assert len(nms(np.repeat(flipped[None], 5, 0), np.linspace(1, 0.5, 5))) == 5
    # the exponential parameterisation never turns a box inside out
    a = detector.anchors()
    out = detector.decode(np.random.default_rng(1).normal(0, 3, (len(a), 4)), a)
    assert np.all(out[:, 2] > out[:, 0]) and np.all(out[:, 3] > out[:, 1])


def ap_functions(step):
    return load(step, cut="\ngts = ")["average_precision"]


def test_ap_small_case_and_duplicates():
    good, bad = ap_functions("s06_ap.py"), ap_functions("s07_double_match.py")
    gt = [np.array([[0, 0, 10, 10], [20, 0, 30, 10]], float)]
    pred = [(np.array([[0, 0, 10, 10], [20, 0, 30, 10]], float), np.array([0.9, 0.8]))]
    assert good(pred, gt)[0] == pytest.approx(1.0)
    twice = [(np.repeat(pred[0][0], 2, 0), np.array([0.9, 0.85, 0.8, 0.75]))]
    assert good(twice, gt)[0] <= 1.0
    assert bad(twice, gt)[0] > 1.0                        # duplicates rewarded


def test_doubling_the_predictions_never_raises_the_fixed_ap():
    good = ap_functions("s06_ap.py")
    rng = np.random.default_rng(2)
    for _ in range(20):
        gt = [boxes(rng, 3)]
        pb = np.concatenate([gt[0] + rng.normal(0, 1, (3, 4)), boxes(rng, 2)])
        sc = rng.uniform(0, 1, 5)
        once = good([(pb, sc)], gt)[0]
        dup = good([(np.repeat(pb, 2, 0), np.repeat(sc, 2) - [0, 1e-3] * 5)], gt)[0]
        assert dup <= once + 1e-12


def test_every_object_gets_an_anchor_with_the_best_anchor_rule():
    from lab.detscenes import make_scenes
    a = detector.anchors()
    alone_best = alone_thr = 0
    for s in make_scenes(200, seed=9):
        for best in (True, False):
            t = detector.assign(a, s.boxes, best=best)
            missing = sum(not (t == k + 1).any() for k in range(len(s.boxes)))
            alone_best += missing if best else 0
            alone_thr += 0 if best else missing
    assert alone_thr > 50 and alone_best <= 2


def test_huge_anchors_all_tie_on_anchor_zero():
    a = detector.anchors((128.0, 256.0, 512.0))
    t = detector.assign(a, np.array([[10, 10, 20, 20], [40, 40, 52, 50]], float))
    assert np.nonzero(t > 0)[0].tolist() == [0]


def test_offsets_round_trip():
    rng = np.random.default_rng(3)
    a = detector.anchors()[rng.integers(0, 192, 100)]
    b = boxes(rng, 100)
    assert np.allclose(detector.decode(detector.encode(b, a), a), b)


def test_focal_loss_reduces_to_cross_entropy_and_spares_easy_examples():
    logit = torch.tensor([3.0, -3.0, 0.5, -4.6])
    positive = torch.tensor([True, False, True, False])
    ce = detector.objectness_loss(logit, positive)
    fl0 = detector.objectness_loss(logit, positive, focal=True, gamma=0.0, alpha=0.5)
    assert torch.allclose(fl0, ce / 2)
    fl = detector.objectness_loss(logit, positive, focal=True)
    p_true = torch.sigmoid(torch.tensor([3.0, 3.0, 0.5, 4.6]))
    w = torch.tensor([0.25, 0.75, 0.25, 0.75])
    assert torch.allclose(fl, w * (1 - p_true) ** 2 * ce)
    assert fl[3] / ce[3] < 1e-4


def test_output_rows_follow_the_anchor_order():
    """Make the head fire for one anchor size only; the rows that fire must be that size's anchors."""
    torch.manual_seed(0)
    model = detector.OneStage()
    with torch.no_grad():
        model.head.weight.zero_()
        model.head.bias.zero_()
        model.head.bias[1 * 9] = 5.0                       # objectness of anchor size 1, every cell
    obj, _, _ = model(torch.zeros(2, 3, 64, 64))
    fired = np.nonzero(obj[0].detach().numpy() > 1)[0]
    assert fired.tolist() == list(range(1, 192, 3))
    a = detector.anchors()
    assert np.allclose(a[fired, 2] - a[fired, 0], 16.0)


def test_roi_samples_follow_the_box():
    stub = type("Stub", (), {})()
    stub.backbone = torch.nn.Sequential(*[torch.nn.Identity()] * 4)
    names = load("s14_two_stage.py", start="def roi_features", cut="\ndef labelled",
                 names={"torch": torch, "F": torch.nn.functional, "model": stub})
    ramp = torch.arange(16.0).repeat(16, 1)[None, None].expand(1, 1, 16, 16)   # value = column
    box = np.array([[8.0, 8.0, 24.0, 24.0]])
    f = names["roi_features"](ramp, [box], n=4).view(4, 4)
    x = 8 + (np.arange(4) + 0.5) / 4 * 16                  # sample columns in pixels
    assert np.allclose(f[0].numpy(), x / 4 - 0.5, atol=1e-5)  # cell centres at 4 j + 2


def test_set_loss_is_blind_to_the_order_of_the_queries():
    from lab.detscenes import make_scenes
    scenes = make_scenes(3, seed=4)
    torch.manual_seed(0)
    logits, bx = torch.randn(3, 8, 5), torch.rand(3, 8, 4)
    perm = torch.randperm(8)
    a = detr.set_loss(logits, bx, scenes)
    b = detr.set_loss(logits[:, perm], bx[:, perm], scenes)
    assert torch.allclose(a, b)
    # with a fixed pairing instead of the matching, the order matters
    text = (STEPS / "detr.py").read_text(encoding="utf8")
    old = "        q, o = hungarian(cost.detach().numpy())\n"
    assert text.count(old) == 1
    ns = {}
    exec(text.replace(old, "        q, o = np.arange(len(s.labels)), np.arange(len(s.labels))\n")
         .replace('if __name__ == "__main__":', "if False:"), ns)
    fixed = ns["set_loss"]
    assert not torch.allclose(fixed(logits, bx, scenes), fixed(logits[:, perm], bx[:, perm], scenes))
