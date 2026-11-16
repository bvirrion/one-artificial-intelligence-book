"""The chapter's measurements on real scenes, with no model: the edit's exact targets, the
masks, the seam and the object comparison."""
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))

from s01_partial import SCENES  # noqa: E402
from s02_sdedit import outside, recolour  # noqa: E402
from s06_replace import KNOWN, SOME  # noqa: E402
from s07_seam import seam  # noqa: E402
from s10_cannot import kept  # noqa: E402


def test_the_exact_edit_changes_one_word_and_only_the_object():
    captions, target = recolour(SCENES)
    for old, new in zip(SCENES.captions, captions, strict=True):
        assert sum(a != b for a, b in zip(old.split(), new.split(), strict=True)) == 1
    keep = outside(SCENES)
    assert torch.equal(target * keep, SCENES.images * keep)
    assert (target - SCENES.images).abs().amax() > 0.5


def test_the_hole_covers_each_object():
    assert KNOWN.shape == (SOME, 1, 32, 32) and 0.05 < 1 - KNOWN.mean() < 0.4
    for objs, known in zip(SCENES.objects[:SOME], KNOWN, strict=True):
        r, c = (int(v) for v in objs[0].centre)
        assert known[0, r, c] == 0


def test_real_scenes_have_no_seam_and_keep_their_objects():
    step, real = seam(SCENES.images[:SOME])
    assert torch.equal(step, real) and real.mean() < 0.02
    for image, objs in zip(SCENES.images[:8], SCENES.objects[:8], strict=True):
        moved, iou = kept(image, objs[0])
        assert moved < 1.0 and iou > 0.7
