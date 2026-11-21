"""lab.genzoo: shapes at each depth, batched helpers equal to the plain calls, scene labels by hand, cache keys,
and one tiny cached run end to end in a temporary cache (about 10 s; it reads the approved Fashion-MNIST cache, and
is skipped where that cache is absent, as in CI)."""
import lab.genzoo as Z
import pytest
import torch
from lab.images import CACHE, SHAPES
from lab.scenes import COLOURS, make_scenes

# The classifier trains in a worker process, so no stand-in dataset can be patched in from here.
FASHION = CACHE / "fashion-train-images-idx3-ubyte.gz"


def test_features_have_the_documented_sizes_at_each_depth():
    net = Z.SmallCNN(3, 24, width=8, size=32)
    x = torch.rand(5, 3, 32, 32, generator=torch.Generator().manual_seed(0))
    assert [tuple(net.features(x, d).shape) for d in (1, 2, 3)] == [(5, 8), (5, 16), (5, 128)]
    assert tuple(net(x).shape) == (5, 24)
    with pytest.raises(ValueError):
        net.features(x, 4)


def test_batched_helpers_equal_the_plain_calls():
    net = Z.SmallCNN(width=8).eval()
    x = torch.rand(7, 1, 28, 28, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        assert torch.allclose(net.embed(x, 2, batch=3), net.features(x, 2), atol=1e-6)
        assert torch.allclose(net.probs(x, batch=2), net(x).softmax(1), atol=1e-6)
    assert torch.allclose(net.probs(x).sum(1), torch.ones(7))


def test_the_seed_fixes_the_weights_and_leaves_the_global_stream_alone():
    torch.manual_seed(123)
    before = torch.rand(1)
    torch.manual_seed(123)
    a, b, c = Z.SmallCNN(seed=0), Z.SmallCNN(seed=0), Z.SmallCNN(seed=1)
    assert torch.equal(torch.rand(1), before)
    assert torch.equal(a.hidden.weight, b.hidden.weight) and not torch.equal(a.hidden.weight, c.hidden.weight)


def test_scene_labels_are_colour_times_four_plus_shape_of_the_first_object():
    scenes = make_scenes(20, seed=3)
    want = [list(COLOURS).index(o[0].colour) * 4 + SHAPES.index(o[0].shape) for o in scenes.objects]
    assert Z.scene_labels(scenes).tolist() == want
    assert all(0 <= v < 24 for v in want)


def test_cache_keys_change_with_every_setting():
    base = Z._stem("fashion_vae", {**Z.VAE, "beta": 1.0})
    assert base == Z._stem("fashion_vae", {"beta": 1.0, **Z.VAE})
    assert base != Z._stem("fashion_vae", {**Z.VAE, "beta": 2.0})
    assert base != Z._stem("fashion_vae", {**Z.VAE, "beta": 1.0, "steps": 1})
    assert base != Z._stem("fashion_classifier", {**Z.VAE, "beta": 1.0})


@pytest.mark.skipif(not FASHION.exists(), reason="no Fashion-MNIST cache here (CI): tools/fetch_data.py deep-learning")
def test_a_tiny_cached_classifier_trains_once_then_loads_frozen(tmp_path, monkeypatch):
    monkeypatch.setenv("LAB_CACHE", str(tmp_path))
    assert not Z.is_cached("fashion_classifier", steps=3)
    a = Z.fashion_classifier(steps=3)
    assert Z.is_cached("fashion_classifier", steps=3)
    b = Z.fashion_classifier(steps=3)
    assert 0.0 <= a.report["test_accuracy"] <= 1.0 and a.report["settings"]["steps"] == 3
    assert all(not p.requires_grad for p in a.parameters()) and not a.training
    assert all(torch.equal(p, q) for p, q in zip(a.state_dict().values(), b.state_dict().values(), strict=True))
    assert len(list(tmp_path.glob("genzoo-fashion_classifier-*.pt"))) == 1
