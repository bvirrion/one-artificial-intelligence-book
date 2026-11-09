"""The project's pieces, each with the mutant its test must catch. Short runs only."""
from pathlib import Path

import numpy as np
import torch
from torch import nn

STEPS = Path(__file__).resolve().parents[1] / "steps"
NO_INTERVAL = ("        ok = ok and bootstrap_ci(chosen, stat=np.mean)[0] > bootstrap_ci(naive, stat=np.mean)[1]", "        pass")
TRUNCATION_AS_FALL = ("            rows.append((s, a, r, s2, terminated))", "            rows.append((s, a, r, s2, done or terminated or truncated))")
LEAK_BLIND = ('"leak": last_seed >= 10_000 or first_seed >= 10_000}', '"leak": last_seed > 10_000 or first_seed > 10_000}')
PENALTY_SIGN = ("alpha * (torch.logsumexp(out, 1) - taken).mean()", "alpha * (taken - torch.logsumexp(out, 1)).mean()")
NO_DONE = ("y = r[i] + 0.99 * (1 - done[i]) * target(s2[i]).gather", "y = r[i] + 0.99 * target(s2[i]).gather")
LATE_DISCOUNT = ("            discounted += 0.99 ** total * r", "            discounted += 0.99 ** (total + 1) * r")
PESSIMISTIC_START = ("    q = np.zeros((49, 4))", "    q = np.full((49, 4), -10.0)")


def load(step, edits=()):
    """A step's definitions: its text above its last block, with edits."""
    text = (STEPS / step).read_text(encoding="utf8").rsplit("\n\n\n", 1)[0]
    for old, new in edits:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    names = {"__file__": str(STEPS / step)}
    exec(text, names)
    return names


class Balancer(nn.Module):
    """The logger's balancer as a network: its logits favour the push the controller would make."""

    def forward(self, s):
        z = s[..., 2] + 0.5 * s[..., 3] + 0.05 * s[..., 0] + 0.1 * s[..., 1]
        return torch.stack([-z, z], -1)


def test_acceptance_needs_a_margin_where_naive_should_fail():
    for edits, right in (((), True), ((NO_INTERVAL,), False)):
        ns = load("s01_acceptance.py", edits)
        same = np.full(20, 480.0) + np.arange(20) % 3
        assert (not ns["accept"](same, same, 450.0, True)) == right


def test_only_falls_are_terminal():
    for edits, right in (((), True), ((TRUNCATION_AS_FALL,), False)):
        ns = load("s02_logs.py", edits)
        log, returns, _ = ns["make_log"](0.05, 3, size=1000)
        assert (int(log[4].sum()) == int((returns < 500).sum())) == right


def test_audit_flags_an_evaluation_seed():
    for edits, right in (((), True), ((LEAK_BLIND,), False)):
        ns = load("s03_audit.py", edits)
        log, returns, _ = ns["make_log"](1.0, 10, size=1)
        assert ns["audit"](log, returns, 10)["leak"] == right


def test_cql_penalty_favours_logged_actions():
    for edits, right in (((), True), ((PENALTY_SIGN,), False)):
        ns = load("s05_naive.py", edits)
        log, _, starts = ns["make_log"](0.05, 3, size=2000)
        q, _ = ns["offline_dqn"](log, 0, updates=400, alpha=5.0)
        taken, other, _ = ns["q_report"](q, log, starts)
        assert (taken > other) == right


def test_fqe_stops_at_terminal_transitions():
    for edits, right in (((), True), ((NO_DONE,), False)):
        ns = load("s07_select.py", edits)
        s = torch.randn(256, 4)
        log = [s, Balancer()(s).argmax(1).float(), torch.ones(256), torch.randn(256, 4), torch.ones(256)]
        q = ns["fqe"](log, Balancer(), 0, updates=600)
        assert (abs(ns["estimate"](q, Balancer(), s) - 1.0) < 0.2) == right


def test_discounted_return_of_a_full_episode():
    for edits, right in (((), True), ((LATE_DISCOUNT,), False)):
        ns = load("s08_reveal.py", edits)
        got = ns["true_returns"](Balancer(), episodes=2)
        assert (np.allclose(got[:, 0], 500) and np.allclose(got[:, 1], (1 - 0.99**500) / 0.01)) == right


def test_naive_maze_q_is_lured_off_the_data():
    for edits, right in (((), True), ((PESSIMISTIC_START,), False)):
        ns = load("s11_maze.py", edits)
        rng = np.random.default_rng(0)
        log = ns["collect"]((0, 0), ns["to_corner"], 60, rng) + ns["collect"]((3, 3), ns["to_goal"], 20, rng)
        assert (ns["play"](ns["fitted_q"](log)) == 30 and ns["play"](ns["fitted_q"](log, alpha=1.0)) == 12) == right
