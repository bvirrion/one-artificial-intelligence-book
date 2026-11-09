"""The chapter's methods, each with the mutant its test must catch. Tabular tests use s01's log of 200 episodes
(right and down only); the deep tests train for 1,000 updates, about a second each."""
from pathlib import Path

import numpy as np
import torch

STEPS = Path(__file__).resolve().parents[1] / "steps"
NO_MASK = ("allowed = counts >= least if least else np.ones_like(counts, bool)",
           "allowed = np.ones_like(counts, bool)")
CQL_SIGN = ("alpha * (mu - beta) + beta * (q - target)", "alpha * (beta - mu) + beta * (q - target)")
INVERTED = ("ratio *= pi[s, a] / beta[s, a]", "ratio *= beta[s, a] / pi[s, a]")
ALL_RATIOS = ("pd + GAMMA**t * r * ratio", "pd + GAMMA**t * r")
FQE_MAX = ("GAMMA * (pi * q).sum(1)[s2] * ~done", "GAMMA * q.max(1)[s2] * ~done")
DEEP_SIGN = ("alpha * (torch.logsumexp(out, 1) - taken).mean()", "alpha * (taken - torch.logsumexp(out, 1)).mean()")


def load(step="s10_choose.py", edits=()):
    """A step's definitions: its text above its last block, with edits."""
    text = (STEPS / step).read_text(encoding="utf8").rsplit("\n\n\n", 1)[0]
    for old, new in edits:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    names = {"__file__": str(STEPS / step)}
    exec(text, names)
    return names


def grid_log(ns, eps=0.0, episodes=200, seed=0):
    env = ns["grid"]()
    return env, ns["collect"](env, ns["logger"](eps), episodes, seed)[0]


def test_fitted_q_is_exact_on_the_log_and_fails_off_it():
    ns = load()
    env, log = grid_log(ns)
    q, residual = ns["fitted_q"](log, env.n_states)
    assert residual == 0.0 and ns["play"](env, q) == -50
    assert ns["play"](env, ns["exact_q"](env)) == -8 and round(ns["exact_q"](env)[env.start].max(), 2) == -6.73


def test_constraint_recovers_the_optimum_and_its_mutant_does_not():
    ns = load()
    env, log = grid_log(ns)
    q = ns["fitted_q"](log, env.n_states, least=1)[0]
    assert ns["play"](env, q) == -8 and round(q[env.start].max(), 2) == -6.73
    bad = load(edits=[NO_MASK])
    assert bad["play"](env, bad["fitted_q"](log, env.n_states, least=1)[0]) == -50


def test_cql_is_pessimistic_and_its_sign_mutant_is_not():
    ns = load()
    env, log = grid_log(ns)
    q, best = ns["cql"](log, env.n_states, 1.0), ns["exact_q"](env)
    assert ns["play"](env, q) == -8 and q[env.start].max() < best[env.start].max()
    bad = load(edits=[CQL_SIGN])
    assert bad["play"](env, bad["cql"](log, env.n_states, 1.0)) == -50


def test_closed_form_lowers_the_rare_action():
    ns = load()
    q = ns["conservative"](np.array([1.0, 1.2]), np.array([0.9, 0.1]), np.array([0.0, 1.0]), 0.05)
    assert q.argmax() == 0 and np.allclose(q, [1.05, 0.75])


def is_setup(ns):
    env = ns["grid"]()
    pi, beta = ns["soft_greedy"](ns["exact_q"](env)), ns["logger_probs"](env.n_states, 0.3)
    log = ns["collect"](env, ns["logger"](0.3), 3000, 1)[0]
    return env, pi, beta, ns["episodes_of"](log)


def test_per_decision_is_is_centred_and_tighter_than_ordinary():
    ns = load()
    env, pi, beta, episodes = is_setup(ns)
    ordinary, per_decision = ns["importance"](episodes, pi, beta, 8)
    true = ns["truncated_value"](env, pi, 8)
    error = per_decision.std() / len(per_decision) ** 0.5
    assert abs(per_decision.mean() - true) < 3 * error and per_decision.std() < 0.5 * ordinary.std()


def test_inverted_ratio_mutant_is_biased():
    ns = load(edits=[INVERTED])
    env, pi, beta, episodes = is_setup(ns)
    per_decision = ns["importance"](episodes, pi, beta, 8)[1]
    error = per_decision.std() / len(per_decision) ** 0.5
    assert abs(per_decision.mean() - ns["truncated_value"](env, pi, 8)) > 3 * error


def test_all_ratios_mutant_drops_the_weights():
    ns = load(edits=[ALL_RATIOS])
    env, pi, beta, episodes = is_setup(ns)
    per_decision = ns["importance"](episodes, pi, beta, 16)[1]  # before step 8 every reward is -1 under both
    assert abs(per_decision.mean() - ns["truncated_value"](env, pi, 16)) > 1.0  # the logger's return, not pi's


def test_fqe_evaluates_a_stochastic_policy_and_its_max_mutant_does_not():
    ns = load()
    env, log = grid_log(ns, eps=0.3, episodes=500, seed=2)
    pi = ns["soft_greedy"](ns["exact_q"](env), eps=0.5)
    true = ns["truncated_value"](env, pi, 2000)  # FQE ignores the 50-step limit (exercise 6)
    assert abs(ns["fqe"](log, env.n_states, pi)[env.start] - true) < 0.3
    bad = load(edits=[FQE_MAX])
    assert abs(bad["fqe"](log, env.n_states, pi)[env.start] - true) > 1.0


def test_off_data_flags_the_extrapolating_policy():
    ns = load()
    env, log = grid_log(ns, eps=0.1)
    counts = ns["arrays"](log, env.n_states)[5]
    fitted = ns["greedy"](ns["fitted_q"](log, env.n_states)[0])
    constrained = ns["greedy"](np.where(np.isfinite(q := ns["fitted_q"](log, env.n_states, least=1)[0]), q, -1e9))
    assert ns["off_data"](env, fitted, counts) == 43 and ns["off_data"](env, constrained, counts) == 0


def test_cartpole_log_has_no_terminal_and_cql_balances():
    ns = load("s08_deep_cql.py")
    log = ns["cartpole_log"](episodes=4)
    assert int(log[4].sum()) == 0 and len(log[1]) == 2000
    q = ns["offline_dqn"](log, 0, updates=1000, alpha=1.0)[0]
    with torch.no_grad():
        assert q(log[0]).mean().item() < 100
    assert ns["balance"](q, episodes=3) > 400


def test_dqn_and_the_cql_sign_mutant_fail():
    ns = load("s08_deep_cql.py")
    log = ns["cartpole_log"](episodes=4)
    assert ns["balance"](ns["offline_dqn"](log, 0, updates=1000)[0], episodes=3) < 50
    bad = load("s08_deep_cql.py", [DEEP_SIGN])
    assert bad["balance"](bad["offline_dqn"](log, 0, updates=1000, alpha=1.0)[0], episodes=3) < 50
