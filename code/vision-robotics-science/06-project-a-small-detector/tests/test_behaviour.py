"""The project's harness against known answers: the acceptance rule, the slices stored with
the scenes, the anchors and their box coding, and slice_ap on perfect detections."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import smalldet as sd  # noqa: E402
from s01_acceptance import accept  # noqa: E402


def test_acceptance_uses_the_intervals():
    assert accept((0.82, (0.80, 0.84)), {"s": (0.45, (0.30, 0.60))})[0]
    assert not accept((0.82, (0.80, 0.84)), {"s": (0.21, (0.15, 0.28))})[0]
    assert not accept((0.76, (0.72, 0.80)), {})[0]


def test_scenes_carry_their_slice_and_respect_the_knobs():
    scenes = sd.sliced(40, seed=5)
    assert all(set(s.slice) == set(sd.KNOBS) for s in scenes)
    for s in scenes:
        w = s.boxes[:, 2] - s.boxes[:, 0]
        if s.slice["size"] == "small":
            assert w.max() <= 2 * 5.0 + 1
        lo, hi = sd.KNOBS["crowding"][s.slice["crowding"]][0]
        assert lo <= len(s.boxes) <= hi


def test_anchor_grids_and_box_coding_round_trip():
    assert len(sd.anchors(8)) == 8 * 8 * 3 and len(sd.anchors(16)) == 16 * 16 * 3
    a = sd.anchors(8)[:5]
    boxes = a + np.array([1.0, -2.0, 3.0, 0.5], np.float32)
    assert np.allclose(sd.decode(sd.encode(boxes, a), a), boxes, atol=1e-4)


def test_every_object_gets_an_anchor():
    s = sd.sliced(5, seed=6)
    for scene in s:
        t = sd.assign(sd.anchors(8), scene.boxes)
        assert set(np.unique(t[t > 0])) == set(range(1, len(scene.boxes) + 1))


def test_detector_shapes_for_both_grids():
    x = torch.zeros(2, 3, 64, 64)
    for grid in (8, 16):
        obj, logits, d = sd.Detector(grid)(x)
        assert obj.shape == (2, grid * grid * 3) and logits.shape == (2, grid * grid * 3, sd.CLASSES)
        assert d.shape == (2, grid * grid * 3, 4)


def test_perfect_detections_score_one():
    scenes = sd.sliced(20, seed=7)
    found = [(s.boxes, np.ones(len(s.boxes)), s.labels) for s in scenes]
    ap, (lo, hi) = sd.slice_ap(found, scenes, boots=20)
    assert ap == 1.0 and lo == hi == 1.0
