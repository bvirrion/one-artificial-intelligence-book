"""Class maps, mean IoU and its background trap, boundary error, Dice, the crop and paste of the
mask head, the best-of-k loss, mask AP and the leak split, each against the version it rejects."""
import sys
from pathlib import Path

import numpy as np
import torch
from lab.detscenes import make_scene

HERE = Path(__file__).resolve().parents[1]
STEPS = HERE / "steps"
sys.path.insert(0, str(STEPS))

import instances  # noqa: E402
import prompted  # noqa: E402
import segnets  # noqa: E402


def load(name, edits=(), start=None, cut=None, names=None):
    text = (STEPS / name).read_text(encoding="utf8")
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


def test_class_map_and_the_background_trap():
    s = make_scene(6)
    m = segnets.class_map(s)
    assert set(np.unique(m)) == {0, *(s.labels + 1).tolist()}
    assert (m > 0).sum() == s.masks.any(0).sum()
    everywhere = np.zeros_like(m)
    miou, per_class = segnets.mean_iou(everywhere, m)
    present = len(np.unique(m))
    assert np.isclose(miou, (m == 0).mean() / present)      # one class right, the rest at 0
    assert (everywhere == m).mean() > 0.8                     # and pixel accuracy looks fine
    assert sum(np.isnan(per_class)) == segnets.CLASSES - present


def test_boundary_error_is_zero_on_truth_and_about_one_for_a_shift():
    truth = np.stack([segnets.class_map(make_scene(i)) for i in range(20)])
    assert segnets.boundary_error(truth, truth) == 0
    shifted = segnets.boundary_error(np.roll(truth, 1, axis=2), truth)
    assert 0.5 < shifted < 1.0                    # vertical edges move by one, horizontal ones not


def test_dice_loss_rewards_the_small_class_where_cross_entropy_barely_notices():
    truth = torch.tensor(segnets.class_map(make_scene(6)))[None]
    perfect = 20 * torch.nn.functional.one_hot(truth, 5).permute(0, 3, 1, 2).float()
    background = torch.zeros_like(perfect)
    background[:, 0] = 20
    assert segnets.dice_loss(perfect, truth) < 0.01
    assert segnets.dice_loss(background, truth) > 0.6
    ce = torch.nn.functional.cross_entropy(background, truth)
    assert ce < 20 * (truth > 0).float().mean() + 1e-3        # bounded by the share of objects


def test_crop_then_paste_rebuilds_a_mask_and_a_paste_without_the_margin_does_not():
    s = make_scene(6)
    t = torch.tensor(s.masks[:, None].astype(np.float32))
    c = torch.nn.functional.grid_sample(t, instances.grid(s.boxes), align_corners=False)[:, 0]
    logits = torch.logit(c.clamp(1e-4, 1 - 1e-4))
    bad = load("instances.py", edits=[("    b = grown(box)[0]\n",                 # margin forgotten
                                       "    b = torch.as_tensor(box, dtype=torch.float32)[0]\n")],
               names={"__name__": "bad", "__file__": str(STEPS / "instances.py")})["paste"]
    for k in range(len(s.boxes)):
        for f, low in ((instances.paste, 0.97), (bad, None)):
            p = f(logits[k], s.boxes[k][None]).numpy() > 0
            iou = (p & s.masks[k]).sum() / (p | s.masks[k]).sum()
            if low:
                assert iou > low
            else:
                assert iou < 0.9


def test_best_of_k_loss_takes_the_best_output_only():
    target = (torch.rand(2, 64, 64) > 0.5).float()
    right = 30 * (2 * target - 1)
    wrong = -right
    masks = torch.stack([wrong, right, wrong], 1)
    scores = torch.tensor([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
    assert prompted.loss_fn(masks, scores, target) < 1e-3
    mean_loss = torch.nn.functional.binary_cross_entropy_with_logits(
        masks, target[:, None].expand_as(masks))
    assert mean_loss > 10                              # averaging the outputs would punish this


def test_mask_ap_is_one_for_the_truth_and_drops_for_a_duplicate():
    names = load("s10_mask_ap.py", cut="\nval = data()")
    scenes = [make_scene(i) for i in range(10)]
    perfect = [(np.ones(len(s.masks)), s.labels, s.masks) for s in scenes]
    assert all(names["mask_ap"](perfect, scenes, c) == 1.0 for c in range(4))
    double = [(np.r_[np.ones(len(s.masks)), 0.5], np.r_[s.labels, s.labels[0]],
               np.concatenate([s.masks, s.masks[:1]])) for s in scenes]
    assert names["mask_ap"](double, scenes, 0) == 1.0     # a duplicate ranked last costs nothing
    early = [(np.r_[np.full(len(s.masks), 0.5), 1.0], *d[1:]) for s, d in zip(scenes, double,
                                                                              strict=True)]
    assert names["mask_ap"](early, scenes, int(scenes[0].labels[0])) < 1.0


def test_split_by_scene_shares_no_scene_and_the_random_split_shares_almost_all():
    for split, low, high in (("crops", 0.95, 1.0), ("scenes", 0.0, 0.0)):
        train, test = segnets.leak_data(split)
        seen = {c.scene for c in train}
        share = np.mean([c.scene in seen for c in test])
        assert low <= share <= high
        assert len(train) == 512 and len(test) == 128
