"""The project's functions on small inputs: no download, no cached run."""
import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import s01_design  # noqa: E402
import s07_fine_tune  # noqa: E402
from s01_design import (  # noqa: E402
    COUNTS,
    SEEDS,
    accept,
    control,
    curve,
    frozen,
    labelled_y,
    labels,
    show,
    subset,
    test_y,
)
from s02_matrix import encoder  # noqa: E402
from s03_scratch import scratch  # noqa: E402
from s09_curve import break_even  # noqa: E402
from s10_accept import controls  # noqa: E402


def noise(n, seed):
    """Features that know nothing: random numbers, 8 per image."""
    g = torch.Generator().manual_seed(seed)
    return torch.randn(3_000, 8, generator=g), torch.randn(3_000, 8, generator=g)


def oracle(n, seed):
    """Features that are the label itself, one-hot: a perfect encoder."""
    return torch.eye(8)[labelled_y], torch.eye(8)[test_y]


def good_table(value=0.5):
    return {n: [value] * len(SEEDS) for n in COUNTS}


def test_subsets_are_nested_fixed_by_seed_and_differ_between_seeds():
    for seed in SEEDS:
        assert set(subset(30, seed).tolist()) <= set(subset(100, seed).tolist())
        assert torch.equal(subset(300, seed), subset(300, seed))
        assert sorted(subset(3_000, seed).tolist()) == list(range(3_000))
    assert not torch.equal(subset(30, 0), subset(30, 1))


def test_the_three_sets_are_different_images():
    assert not torch.equal(s01_design.pool[:3], s01_design.labelled_x[:3])
    assert not torch.equal(s01_design.labelled_x[:3], s01_design.test_x[:3])
    x, y = labels(100, 1)
    assert x.shape == (100, 3, 32, 32) and torch.equal(y, labelled_y[subset(100, 1)])


def test_curve_has_every_count_and_seed_and_reads_the_features():
    table = curve(oracle)
    assert sorted(table) == list(COUNTS) and all(len(v) == len(SEEDS) for v in table.values())
    assert min(table[1_000]) > 0.99
    assert max(curve(noise)[1_000]) < 0.2


def test_frozen_builds_one_encoder_per_seed_whatever_the_count():
    built = []
    features = frozen(lambda seed: built.append(seed) or encoder(3, seed))
    for n in (30, 100):
        for seed in (0, 1):
            features(n, seed)
    assert built == [0, 1]


def test_the_control_is_near_chance_for_any_features():
    assert control(oracle) < 1 / 8 + 0.05 and control(noise) < 1 / 8 + 0.05
    assert abs(controls(oracle, shuffles=10) - 1 / 8) < 0.06


def test_accept_passes_a_complete_table_and_names_each_problem():
    tables = {"pixels": good_table(), "untrained encoder": good_table(), "m": good_table()}
    controls_ok = dict.fromkeys(tables, 0.12)
    assert accept(tables, controls_ok, {"m": [0.05, 0.1]}) == []
    assert accept({"m": good_table()}, {"m": 0.1}, {}) == ["no pixels baseline",
                                                            "no untrained encoder baseline"]
    short = {**tables, "m": {n: [0.5] * 2 for n in COUNTS}}
    assert any("not every label count" in p for p in accept(short, controls_ok, {}))
    assert any("no shuffled-label control" in p for p in accept(tables, {}, {}))
    assert any("not chance" in p for p in accept(tables, {**controls_ok, "m": 0.9}, {}))
    assert any("collapse detector" in p for p in accept(tables, controls_ok, {"m": [0.01]}))


def test_a_probe_fitted_on_the_test_set_fails_the_acceptance_test(monkeypatch):
    real = s01_design.linear_probe
    monkeypatch.setattr(s01_design, "linear_probe", lambda a, b, c, d: real(c, d, c, d))
    tables = {"pixels": good_table(), "untrained encoder": good_table(), "m": good_table()}
    leaky = {name: control(oracle) for name in tables}
    assert len(accept(tables, leaky, {})) == 3


def test_show_prints_the_means_and_the_widest_gap(capsys):
    show("m", {30: [0.1, 0.3, 0.2], 100: [0.5, 0.5, 0.5]})
    assert capsys.readouterr().out.split() == ["m", "0.200", "0.500", "0.200"]


def test_break_even_interpolates_on_a_log_scale():
    ahead = {n: [0.8] * 3 for n in COUNTS}
    behind = {30: [0.7] * 3, 100: [0.9] * 3, 300: [0.9] * 3, 1_000: [0.9] * 3, 3_000: [0.9] * 3}
    assert break_even(ahead, behind, 0) == pytest.approx(30 * (100 / 30) ** 0.5)
    assert break_even(behind, ahead, 0) == 0.0
    assert break_even(ahead, {n: [0.5] * 3 for n in COUNTS}, 0) == math.inf


def test_scratch_trains_the_seeds_encoder_on_its_labels():
    f, losses = scratch({"n": 30, "seed": 1, "steps": 2, "lr": 3e-3})
    assert len(losses) == 2 and not torch.equal(f[0].weight, encoder(3, 1)[0].weight)


def test_fine_tune_starts_from_the_pretrained_encoder(monkeypatch):
    start = encoder(3, 7)
    seeds = []
    monkeypatch.setattr(s07_fine_tune, "pretrained", lambda seed: seeds.append(seed) or (start, 0, 0))
    f, losses = s07_fine_tune.fine_tune({"n": 30, "seed": 2, "steps": 1, "lr": 0.0})
    assert f is start and seeds == [2] and len(losses) == 1 and f.training


def bn_network():
    """A small stand-in for chapter 21's network: a convolution, batch norm and pooling."""
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Conv2d(1, 4, 3), torch.nn.BatchNorm2d(4),
                              torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten())
    net.train()  # left in training mode, as a network often is after training
    return net, 0.5, 0.25


def test_extract_reads_in_evaluation_mode_whatever_the_order(monkeypatch):
    import s08_transfer
    parts = bn_network()
    net = parts[0]
    monkeypatch.setattr(s08_transfer, "network", lambda: parts)
    x, y = s01_design.textures(1_200, 7)
    before = net[1].running_mean.clone()
    plain = s08_transfer.extract(x)
    assert torch.equal(net[1].running_mean, before)  # nothing moved
    assert torch.allclose(plain, s08_transfer.extract(x, sort_by=y), atol=1e-5)
    assert plain.shape == (1_200, 4)


def test_extract_in_training_mode_depends_on_the_batch_and_keeps_the_order(monkeypatch):
    import s08_transfer
    parts = bn_network()
    monkeypatch.setattr(s08_transfer, "network", lambda: parts)
    x, y = s01_design.textures(1_200, 7)
    stored, by_class = s08_transfer.extract(x, True), s08_transfer.extract(x, True, sort_by=y)
    assert not torch.allclose(stored, by_class, atol=1e-3)
    one = s08_transfer.extract(x[:500], True)  # the first batch alone: the same images, same rows
    assert torch.allclose(stored[:500], one, atol=1e-5)
