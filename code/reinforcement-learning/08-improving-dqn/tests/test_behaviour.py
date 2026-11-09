"""The chapter's estimators, heads and projections, with mutants each test must catch."""
import math
from pathlib import Path

import numpy as np
import pytest
import torch

STEPS = Path(__file__).resolve().parents[1] / "steps"


def load(step, stop):
    names = {}
    exec((STEPS / step).read_text(encoding="utf8").split(stop)[0], names)
    return names


CHAIN = load("s03_double_q.py", '\n\nprint("episode')
BLIND = load("s08_blind_cliffwalk.py", '\n\nprint("updates')
WEIGHTS = load("s09_weights.py", '\n\nprint("the true')
NSTEP = load("s10_n_step.py", '\n\nprint(f"Q(start')
CAT = load("s11_categorical.py", "\n\nprobs = learn(0)")
LOST = load("s14_lost_mass.py", "\n\nprobs = torch")
HEADS = load("s07_uncentred.py", "\n\ndef evaluate")
DDQN = load("s05_double_dqn.py", "\n\ndef run(")


def test_max_of_two_normals_is_biased_by_one_over_root_pi():
    x = np.random.default_rng(0).normal(size=(200000, 2))
    assert x.max(axis=1).mean() == pytest.approx(1 / math.sqrt(math.pi), abs=0.01)


def test_double_q_removes_the_peak():
    left_q, _ = CHAIN["q_learning"]()
    left_d, _ = CHAIN["double_q"]()
    assert left_q[24] > 0.85 and left_d[24] < 0.35 and left_d[299] < 0.1


def test_mutant_double_q_with_one_table_peaks():
    names = dict(CHAIN)
    exec("def double_q(seed=0):\n    return q_learning(seed)\n", names)
    assert names["double_q"]()[0][24] > 0.85


def test_blind_memory_and_prioritised_replay_is_faster():
    mem = BLIND["memory"](4, np.random.default_rng(0))
    assert len(mem) == 41 and ((mem[:, 0] == 3) & (mem[:, 1] == 1)).sum() == 3
    uniform = np.median([BLIND["learn"](4, "uniform", s) for s in range(10)])
    proportional = np.median([BLIND["learn"](4, "proportional", s) for s in range(10)])
    assert proportional < uniform / 2


def test_largest_first_can_hang():
    assert None in [BLIND["learn"](4, "largest", s, cap=5000) for s in range(10)]


def test_weights_remove_the_bias_and_their_absence_does_not():
    v0, mean = WEIGHTS["estimate"](0, 0.6, 1.0)
    assert v0 == pytest.approx(mean, abs=0.25)
    v1, mean = WEIGHTS["estimate"](0, 0.6, 0.0)
    assert v1 > 1.6 * mean


def test_n_step_one_reaches_the_truth_and_ten_settles_low():
    one = np.median([NSTEP["learn"](1, s)[-1] for s in range(20)])
    ten = np.median([NSTEP["learn"](10, s)[-1] for s in range(20)])
    assert one == pytest.approx(0.9**5, abs=0.01) and ten < 0.3


def test_projection_keeps_mass_and_mean():
    probs = torch.softmax(torch.randn(6, 51, generator=torch.Generator().manual_seed(1)), dim=1)
    for r, gamma in ((0.0, 1.0), (0.0, 0.9), (0.3, 0.9), (0.4, 0.95)):
        out = CAT["project"](probs, torch.full((6,), r), gamma)
        assert torch.allclose(out.sum(dim=1), torch.ones(6), atol=1e-5)
        assert torch.allclose((out * CAT["ATOMS"]).sum(dim=1), r + gamma * (probs * CAT["ATOMS"]).sum(dim=1), atol=1e-4)


def test_mutant_projection_without_the_fix_loses_mass():
    probs = torch.full((1, 51), 1 / 51)
    assert float(LOST["project"](probs, torch.zeros(1), 1.0).sum()) < 0.5


def test_dueling_value_is_the_mean_of_q_and_uncentred_is_not():
    torch.manual_seed(0)
    x = torch.eye(HEADS["N"])[:4]
    duel, unc = HEADS["Dueling"](5), HEADS["Uncentred"](5)
    with torch.no_grad():
        unc.load_state_dict(duel.state_dict())
        v = duel.v(duel.body(x))[:, 0]
        assert torch.allclose(duel(x).mean(dim=1), v, atol=1e-6)
        assert not torch.allclose(unc(x).mean(dim=1), v, atol=1e-3)
        for k in (0.0, 3.0):
            unc.v.bias += k
            unc.q.bias -= k
        assert torch.allclose(unc(x), duel.v(duel.body(x)) + duel.q(duel.body(x)), atol=1e-5)


def test_double_target_with_the_same_copy_is_the_plain_target():
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(2, 16), torch.nn.ReLU(), torch.nn.Linear(16, 10))
    other = torch.nn.Sequential(torch.nn.Linear(2, 16), torch.nn.ReLU(), torch.nn.Linear(16, 10))
    xs = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    assert torch.allclose(DDQN["double"](net, net, xs), DDQN["bootstrap"](net, net, xs))
    assert DDQN["values"](net, xs)[0, 2:].isinf().all()
    assert not torch.allclose(DDQN["double"](net, other, xs), DDQN["bootstrap"](net, other, xs))
