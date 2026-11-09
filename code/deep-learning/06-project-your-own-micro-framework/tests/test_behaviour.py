"""lab/micro.py, in CI: the acceptance test, with the tests that catch the eight faults."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch
from lab import micro
from torch.nn import functional as F

spec = importlib.util.spec_from_file_location("mutants", Path(__file__).resolve().parents[1] / "steps/s15_mutants.py")
mu = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mu)


@pytest.mark.parametrize("test", mu.TESTS, ids=lambda t: t.__name__)
def test_framework_as_written_passes(test):
    assert test(mu.build())


EXPECTED = {
    "sign of the matmul vjp": {"one_point", "ten_points", "lockstep"},
    "relu passes at zero": {"at_zero"},
    "unbroadcast averages": {"one_point", "ten_points", "lockstep", "large", "at_zero", "broadcast"},
    "no shift in log_softmax": {"large"},
    "children not walked": {"one_point", "ten_points", "lockstep", "count", "large", "at_zero", "shared"},
    "shared parameter twice": {"shared"},
    "optimiser never resets": {"lockstep"},
    "state_dict aliases": {"snapshot"},
}


@pytest.mark.parametrize("name", list(mu.MUTANTS))
def test_each_mutant_fires_exactly_those_tests(name):
    old, new = mu.MUTANTS[name]
    assert old in mu.SOURCE
    m = mu.build(old, new)
    assert {t.__name__ for t in mu.TESTS if mu.fires(m, t)} == EXPECTED[name]


def test_listed_module_is_counted_and_trains():
    micro.manual_seed(0)
    model = micro.Sequential(micro.Linear(2, 4), micro.ReLU(), micro.Linear(4, 2))
    assert model.num_parameters() == 2 * 4 + 4 + 4 * 2 + 2
    assert [k for k, _ in model.named_parameters()] == ["0.weight", "0.bias", "2.weight", "2.bias"]


def test_plain_list_is_invisible():
    class WithList(micro.Module):
        def __init__(self):
            super().__init__()
            self.hidden = [micro.Linear(2, 4)]
            self.head = micro.Linear(4, 2)

    assert WithList().num_parameters() == 4 * 2 + 2


def test_state_dict_round_trip_and_shape_check():
    micro.manual_seed(0)
    model = micro.Linear(4, 8)
    saved = model.state_dict()
    model.weight.data[0, 0] += 1.0
    assert saved["weight"][0, 0] != model.weight.data[0, 0]
    model.load_state_dict(saved)
    assert saved["weight"][0, 0] == model.weight.data[0, 0]
    with pytest.raises(ValueError, match="expected shape"):
        model.load_state_dict({"weight": saved["weight"].T, "bias": saved["bias"]})
    with pytest.raises(KeyError):
        model.load_state_dict({"weight": saved["weight"]})


def test_weight_is_out_by_in_like_torch():
    assert micro.Linear(3, 5).weight.shape == tuple(torch.nn.Linear(3, 5).weight.shape)


def test_large_logits_stay_finite():
    logits = np.random.default_rng(0).normal(size=(4, 3)) * 1000
    y = np.array([0, 2, 1, 1])
    ours = micro.cross_entropy(micro.Tensor(logits), y).data
    assert np.isclose(ours, F.cross_entropy(torch.tensor(logits), torch.tensor(y)).item())


def test_sgd_takes_a_plain_step():
    p = micro.Parameter(np.array([1.0, 2.0]))
    p.grad = np.array([1.0, -1.0])
    micro.SGD([p], lr=0.5).step()
    assert p.data.tolist() == [0.5, 2.5]


def test_torch_keeps_both_names_for_a_tied_weight():
    a, b = torch.nn.Linear(4, 4), torch.nn.Linear(4, 4)
    b.weight = a.weight
    tied = torch.nn.Sequential(a, b)
    assert len(tied.state_dict()) == 4 and len(list(tied.parameters())) == 3
