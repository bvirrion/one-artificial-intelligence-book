"""What the chapter's code does, with no cached model: patches and back, the embedding as a
convolution, the labels of lab.scene_qa, mirrored labels under augmentation, and the shapes of
both models."""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import runs  # noqa: E402
from lab import scene_qa, scenes, vit  # noqa: E402
from lab.denoisers import patchify, unpatchify  # noqa: E402


def test_patches_round_trip():
    x = scenes.make_scenes(4, 1).images
    assert patchify(x, 4).shape == (4, 64, 48)
    assert torch.equal(unpatchify(patchify(x, 4), 4, 3, (32, 32)), x)


def test_vit_shapes_and_attention():
    torch.manual_seed(0)
    model = vit.ViT(vit.ViTConfig(d=32, heads=2, layers=2))
    out = model.features(torch.zeros(3, 3, 32, 32))
    assert out.shape == (3, 65, 32)
    maps = model.attention_maps()
    assert maps.shape == (2, 3, 2, 65, 65)
    assert torch.allclose(maps.sum(-1), torch.ones(2, 3, 2, 65))


def test_labels_match_the_record():
    s = scenes.make_scenes(200, 3)
    rng = np.random.default_rng(0)
    for objs, cap in zip(s.objects, s.captions, strict=True):
        lab = scene_qa.labels(objs)
        if len(objs) == 1:
            assert scene_qa.LABELS["colour"][lab["colour"]] in cap
            assert scene_qa.LABELS["where"][lab["where"]] in cap and lab["relation"] == -1
        else:
            assert lab["colour"] == -1
        for kind, _, answer in scene_qa.qa(objs, rng):
            assert answer in scene_qa.answer_words(kind)


def test_mirror_relabels():
    s = scenes.make_scenes(100, 4)
    y = torch.tensor(scene_qa.label_table(s.objects))
    flipped = [[scenes.Obj(o.shape, o.colour, o.size, (o.centre[0], 31.999 - o.centre[1]),
                           o.radius) for o in objs] for objs in s.objects]
    want = torch.tensor(scene_qa.label_table(flipped))
    g = torch.Generator().manual_seed(0)
    _, got = runs.augment(s.images, y, torch.Generator().manual_seed(0))
    flip = torch.rand(len(y), generator=g) < 0.5
    for k in ("where", "relation"):
        col = runs.KINDS.index(k)
        assert torch.equal(got[flip, col], want[flip, col])
        assert torch.equal(got[~flip, col], y[~flip, col])


def test_both_models_give_five_logits():
    for kind in ("vit", "cnn"):
        logits = runs.Classifier(kind)(torch.zeros(2, 3, 32, 32))
        assert [z.shape[1] for z in logits] == runs.SIZES
