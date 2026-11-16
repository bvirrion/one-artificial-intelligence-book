"""What the chapter's code does, with no cached model: the loss, the text encoder's padding,
the caption edits of s08, and the held-out combinations."""

import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from common import SEEN, UNSEEN  # noqa: E402
from lab import clip_small  # noqa: E402
from s08_relations import swapped, turned  # noqa: E402


def test_loss_is_symmetric_and_bounded():
    torch.manual_seed(0)
    a, b = F.normalize(torch.randn(8, 32), dim=1), F.normalize(torch.randn(8, 32), dim=1)
    assert torch.isclose(clip_small.clip_loss(a, b, 10.0), clip_small.clip_loss(b, a, 10.0))
    assert abs(float(clip_small.clip_loss(a, b, 0.0)) - math.log(8)) < 1e-5
    assert float(clip_small.clip_loss(a, a, 100.0)) < 0.01


def test_padding_does_not_change_a_caption():
    torch.manual_seed(0)
    enc = clip_small.TextEncoder().eval()
    from lab import scenes
    ids, mask = scenes.encode_captions(["a small red disc at the top"], 8)
    long_ids, long_mask = scenes.encode_captions(["a small red disc at the top"], 12)
    with torch.no_grad():
        assert torch.allclose(enc(ids, mask), enc(long_ids, long_mask), atol=1e-6)


def test_caption_edits():
    c = "a small blue square left of a large yellow cross"
    assert turned(c) == "a small blue square right of a large yellow cross"
    assert swapped(c) == "a large yellow cross left of a small blue square"


def test_held_out_pairs():
    held = set(clip_small.HELD_OUT)
    assert not any((o.colour, o.shape) in held for objs in SEEN.objects for o in objs)
    assert all((o.colour, o.shape) in held for objs in UNSEEN.objects for o in objs)
