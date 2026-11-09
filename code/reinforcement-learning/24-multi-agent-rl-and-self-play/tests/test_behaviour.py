"""The chapter's methods, each with the mutant its test must catch. Small games and short runs only."""
from pathlib import Path

import numpy as np

STEPS = Path(__file__).resolve().parents[1] / "steps"
ONE_SIDED = ("return (A @ q).max() - (p @ A).min()", "return (A @ q).max() - (p @ A).max()")
LAST_ONLY = ("return np.cumsum(xs, 0) / np.arange(1, len(xs) + 1)[:, None]", "return xs")
NO_MEMORY = ("        cp[i] += 1\n        cq[j] += 1\n", "        cp[:], cq[:] = 0, 0\n        cp[i] += 1\n        cq[j] += 1\n")
CALL_STAKE = ('stake = 2 if h.endswith("bb") else 1', 'stake = 1')
OWN_REACH = ("regret[k][0] += reach[1 - me] * sign * (vb - v)", "regret[k][0] += reach[me] * sign * (vb - v)")
GREEDY = ("return np.minimum((rng.random((len(Q), 1)) > cum).sum(1), Q.shape[1] - 1)", "return Q.argmax(1)")
WORST_RESPONSE = ("population.append(int((A @ sigma).argmax()))", "population.append(int((A @ sigma).argmin()))")


def load(step, edits=()):
    """A step's definitions: its text above its last block, with edits."""
    text = (STEPS / step).read_text(encoding="utf8").rsplit("\n\n\n", 1)[0]
    for old, new in edits:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    names = {"__file__": str(STEPS / step)}
    exec(text, names)
    return names


def test_exploitability_is_zero_only_at_the_equilibrium():
    for edits, right in (((), True), ((ONE_SIDED,), False)):
        ns = load("s05_lp.py", edits)
        rng = np.random.default_rng(0)
        A = rng.normal(size=(4, 5))
        p, _ = ns["solve"](A)
        q, _ = ns["solve"](-A.T)
        ok = abs(ns["exploitability"](A, p, q)) < 1e-7 and ns["exploitability"](A, np.full(4, 0.25), q) > 1e-3
        assert ok == right


def test_average_iterate_converges_where_the_last_does_not():
    for edits, right in (((), True), ((LAST_ONLY,), False)):
        ns = load("s03_average.py", edits)
        ps, qs = ns["play"](ns["RPS"], 20_001)
        ap, aq = ns["running_mean"](ps), ns["running_mean"](qs)
        assert (ns["exploitability"](ns["RPS"], ap[-1], aq[-1]) < 0.05) == right


def test_fictitious_play_finds_the_biased_equilibrium():
    for edits, right in (((), True), ((NO_MEMORY,), False)):
        ns = load("s05_lp.py", edits)
        ap, aq = ns["fictitious_play"](ns["BIASED"], 5000)
        assert (np.abs(ap[-1] - [0.25, 0.5, 0.25]).max() < 0.02) == right


def test_kuhn_family_guarantees_minus_one_eighteenth():
    for edits, right in (((), True), ((CALL_STAKE,), False)):
        ns = load("s07_kuhn.py", edits)
        assert np.isclose(ns["guarantee"](ns["kuhn_first_player"](0.2), 0), -1 / 18) == right


def test_cfr_average_approaches_equilibrium():
    for edits, right in (((), True), ((OWN_REACH,), False)):
        ns = load("s08_cfr.py", edits)
        average, _ = ns["cfr"](1000)
        assert (ns["exploitability"](average) < 0.01) == right


def test_boltzmann_exploration_samples_every_action():
    for edits, right in (((), True), ((GREEDY,), False)):
        ns = load("s09_independent.py", edits)
        actions = ns["boltzmann"](np.zeros((3000, 3)), 1.0, np.random.default_rng(0))
        assert (abs(np.bincount(actions, minlength=3) / 3000 - 1 / 3).max() < 0.03) == right


def test_moving_target_starts_at_the_uniform_average():
    ns = load("s10_moving_target.py")
    _, _, seen = ns["independent"](ns["penalty_game"](-100), plays=10, runs=5, every=5)
    assert np.allclose(seen[0], [[-30, 2 / 3, -30]] * 5)


def test_joint_learner_coordinates_where_independents_fail():
    ns = load("s11_joint.py")
    R = ns["penalty_game"](-100)
    a, b = ns["joint"](R, runs=20)
    assert ((a == b) & (a != 1)).all()
    assert ns["outcomes"](*ns["independent"](R, runs=40))[1] > 5


def test_double_oracle_reaches_an_exact_equilibrium():
    for edits, right in (((), True), ((WORST_RESPONSE,), False)):
        ns = load("s12_psro.py", edits)
        A = ns["cyclic_game"](30, seed=1)
        history = ns["psro"](A, ns["nash"], 30)
        assert (history[-1][1] < 1e-7) == right
