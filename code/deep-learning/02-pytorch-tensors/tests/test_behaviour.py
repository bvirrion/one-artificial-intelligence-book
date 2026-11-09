"""What the chapter claims, within tolerances, on small runs: this is what CI checks."""
import os
import tempfile

import numpy as np
import pytest
import torch
from torch import nn


def file_size(t):
    with tempfile.TemporaryDirectory() as tmp:
        torch.save(t, f"{tmp}/t.pt")
        return os.path.getsize(f"{tmp}/t.pt")


def assert_small_file(t, limit=10_000):
    assert file_size(t) < limit


def test_clone_saves_small():
    x = torch.zeros(1_000_000)
    assert_small_file(x[10:20].clone())


def test_mutant_slice_without_clone_fails_the_size_check():
    x = torch.zeros(1_000_000)
    with pytest.raises(AssertionError):
        assert_small_file(x[10:20])


def test_views_share_after_load_when_saved_together():
    x = torch.zeros(100)
    with tempfile.TemporaryDirectory() as tmp:
        torch.save({"a": x[:5], "b": x[3:8]}, f"{tmp}/t.pt")
        d = torch.load(f"{tmp}/t.pt", weights_only=True)
    d["a"][4] = 7.0
    assert d["b"][1].item() == 7.0


def add_noise_in_place(images):
    batch = torch.from_numpy(images)
    batch += 0.1 * torch.randn_like(batch)
    return batch


def add_noise_new(images):
    batch = torch.from_numpy(images)
    return batch + 0.1 * torch.randn_like(batch)


def assert_dataset_unchanged(f):
    data = np.random.default_rng(0).random((10, 4), dtype=np.float32)
    before = data.copy()
    f(data)
    assert np.array_equal(data, before)


def test_new_tensor_leaves_dataset_alone():
    assert_dataset_unchanged(add_noise_new)


def test_mutant_in_place_augmentation_edits_dataset():
    with pytest.raises(AssertionError):
        assert_dataset_unchanged(add_noise_in_place)


def test_reshape_is_a_fixed_reordering_and_differs_from_permute():
    a = torch.arange(3 * 16 * 16.0).reshape(1, 16, 16, 3)
    right = a.permute(0, 3, 1, 2)
    wrong = a.reshape(-1, 3, 16, 16)
    assert right.shape == wrong.shape and not torch.equal(right, wrong)
    assert sorted(wrong.flatten().tolist()) == sorted(a.flatten().tolist())


def test_view_on_permuted_tensor_crashes_and_contiguous_view_does_not():
    b = torch.arange(24.0).reshape(1, 3, 2, 4)
    moved = b.permute(0, 2, 3, 1)
    with pytest.raises(RuntimeError, match="contiguous subspaces"):
        moved.view(1, -1)
    assert moved.contiguous().view(1, -1).shape == (1, 24)


def test_meta_builds_ten_billion_parameters_without_allocating():
    with torch.device("meta"):
        m = nn.Sequential(nn.Linear(100_000, 100_000), nn.ReLU(), nn.Linear(100_000, 10))
    assert sum(p.numel() for p in m.parameters()) == 10_001_100_010
    assert m(torch.zeros(8, 100_000, device="meta")).shape == (8, 10)


def test_device_mismatch_crashes():
    m = nn.Linear(4, 2).to("meta")
    with pytest.raises(RuntimeError, match="device"):
        m(torch.zeros(1, 4))


def test_kept_activations_match_the_hand_count():
    model = nn.Sequential(nn.Linear(1024, 2048), nn.ReLU(), nn.Linear(2048, 2048), nn.ReLU(), nn.Linear(2048, 10))
    weights = {p.untyped_storage().data_ptr() for p in model.parameters()}
    for batch, want in ((16, 16 * (1024 + 2 * 2048) * 4), (32, 32 * (1024 + 2 * 2048) * 4)):
        kept = {}

        def pack(t, kept=kept):
            if t.untyped_storage().data_ptr() not in weights:
                kept[t.untyped_storage().data_ptr()] = t.untyped_storage().nbytes()
            return t

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            out = model(torch.zeros(batch, 1024))
        assert sum(kept.values()) == want
        assert out.requires_grad
