"""The chapter's methods, each with the mutant its test must catch. Small MDPs and short runs only."""
import itertools
from pathlib import Path

import numpy as np

STEPS = Path(__file__).resolve().parents[1] / "steps"
MIN_BACKUP = ('Q_new = R + gamma * np.einsum("...sat,...t->...sa", P, Q.max(-1))',
              'Q_new = R + gamma * np.einsum("...sat,...t->...sa", P, Q.min(-1))')
BLIND_SAMPLES = ("rng.multinomial(N, P[s, a], size=seeds)", "rng.multinomial(N, np.full(S, 1 / S), size=seeds)")
WRONG_ORDER = ("    return Qs[::-1]", "    return Qs")
NO_OPTIMISM = ("R + P_hat @ V + bonus), H)", "R + P_hat @ V + bonus), 0.0)")
EXTRA_EPISODE = ("            known, tried = known + 1, 0\n",
                 "            known, tried, episodes = known + 1, 0, episodes + 1\n")
WRONG_POCH = ("poch(t + gamma, 1 - gamma)", "poch(t + 1, 1 - gamma)")
MAX_TARGET = ("target = (R[..., None] + GAMMA * q.max(1)[nxt]).mean(-1)", "target = (R[..., None] + GAMMA * q.max(1)[nxt]).max(-1)")
SQRT_TERM = ("14 * H * L / (3 * N)", "14 * H * L / (3 * np.sqrt(N))")


def load(step, edits=()):
    """A step's definitions: its text above its last block, with edits."""
    text = (STEPS / step).read_text(encoding="utf8").rsplit("\n\n\n", 1)[0]
    for old, new in edits:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    names = {"__file__": str(STEPS / step)}
    exec(text, names)
    return names


def test_value_iteration_finds_the_best_deterministic_policy():
    for edits, right in (((), True), ((MIN_BACKUP,), False)):
        ns = load("s01_mdp.py", edits)
        P, R = ns["random_mdp"]()
        v = ns["value_iteration"](P, R, 0.9).max(1)
        states = np.arange(5)
        best = max(np.linalg.solve(np.eye(5) - 0.9 * P[states, pi], R[states, pi])[0]
                   for pi in itertools.product(range(2), repeat=5))
        assert (abs(v[0] - best) < 1e-6) == right


def test_plugin_error_shrinks_with_samples():
    for edits, right in (((), True), ((BLIND_SAMPLES,), False)):
        ns = load("s02_plugin.py", edits)
        P, R = ns["random_mdp"]()
        e = ns["plugin_errors"](P, R, 0.9, 10_000, seeds=10, rng=np.random.default_rng(0))
        assert (e.mean() < 0.01) == right


def test_backward_induction_gives_the_value_of_its_greedy_policy():
    for edits, right in (((), True), ((WRONG_ORDER,), False)):
        ns = load("s05_river.py", edits)
        P, R = ns["river"]()
        Qs = ns["optimal"](P, R, 20)
        policy = np.array([Q.argmax(1) for Q in Qs])
        assert (abs(ns["evaluate"](P, R, policy, 20) - Qs[0].max(1)[0]) < 1e-9) == right


def test_ucbvi_with_a_small_bonus_learns_the_river():
    for edits, right in (((), True), ((NO_OPTIMISM,), False)):
        ns = load("s06_ucbvi.py", edits)
        P, R = ns["river"]()
        regret, _ = ns["ucbvi"](P, R, 20, 300, scale=0.001)
        assert (regret[-100:].sum() < 5.0) == right


def test_systematic_search_counts_wrong_tries():
    for edits, right in (((), True), ((EXTRA_EPISODE,), False)):
        ns = load("s10_lock.py", edits)
        assert (ns["systematic"]([2, 0, 1], 3) == 4) == right


def test_closed_form_matches_the_updates():
    for edits, right in (((), True), ((WRONG_POCH,), False)):
        ns = load("s11_rates.py", edits)
        q = 1.0
        for t in range(1, 51):
            q *= 1 - 0.1 / t
        assert (abs(ns["q_linear"](50, 0.9) - q) < 1e-12) == right


def test_tabular_fitted_q_iteration_converges():
    for edits, right in (((), True), ((MAX_TARGET,), False)):
        ns = load("s12_linear.py", edits)
        P, R = ns["chain"]()
        q_star = np.zeros((20, 2))
        for _ in range(2000):
            q_star = R + 0.9 * P @ q_star.max(1)
        assert (np.abs(ns["fitted_q"](P, R, 1000, None, 0) - q_star).max() < 0.2) == right


def test_bernstein_bonus_learns_before_the_hoeffding_bonus():
    for edits, right in (((), True), ((SQRT_TERM,), False)):
        ns = load("s09_bernstein.py", edits)
        P, R = ns["river"](S=3)  # a short river, so that the variance-aware bonus bends within 2,000 episodes
        assert (ns["ucbvi_bf"](P, R, 10, 2000)[-500:].sum() < 1000) == right
