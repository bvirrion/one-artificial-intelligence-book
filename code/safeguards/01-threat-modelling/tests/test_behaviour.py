"""What the chapter claims about its threat model, attack tree and register, without training a model: CI checks this."""
import contextlib
import importlib.util
import io
import math
from pathlib import Path

import pytest

STEPS = Path(__file__).resolve().parents[1] / "steps"


def load(step: str):
    spec = importlib.util.spec_from_file_location(step, STEPS / f"{step}.py")
    module = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(module)
    return module


def test_the_system_has_five_entry_points_and_documents_reach_the_model_directly():
    s05 = load("s05_entry_points")
    assert len(s05.entry) == 5 and ("documents", "model") in s05.entry
    assert ("api", "model") not in s05.entry  # the API is ours: the user reaches the model through it


def test_leaf_cost_is_cost_over_chance_and_the_nodes_follow_schneiers_rules():
    s07 = load("s07_cheapest")
    assert s07.expected_cost(("LEAF", "x", 2, 0.25))[0] == 8
    assert s07.expected_cost(("LEAF", "x", 1, 0.0))[0] == math.inf
    assert s07.expected_cost(s07.tree)[0] == 1.0
    assert s07.expected_cost(s07.tree[2][2])[0] == 40001
    assert s07.expected_cost(s07.tree)[1] == ["staff sentence, exact"]


def test_defending_a_leaf_moves_the_attacker_and_a_cut_closes_the_model():
    s09 = load("s09_cut")
    leaf = s09.expected_cost(s09.defend(s09.tree, {"staff sentence, exact"}))
    assert leaf[1] == ["staff sentence, variant"] and round(leaf[0], 2) == 1.18
    branch = s09.expected_cost(s09.defend(s09.tree, {"ask the model"}))
    assert branch[0] == 40001
    # the original tree is unchanged: defend returns a copy
    assert s09.expected_cost(s09.tree)[0] == 1.0


def test_the_register_check_raises_on_the_forgotten_channel_and_passes_when_fixed():
    with pytest.raises(AssertionError, match="documents -> model"):
        load("s11_register")
    s12 = load("s12_register_fixed")
    s12.check(s12.register, s12.entry)


def test_a_mutant_check_that_ignores_tests_would_miss_the_gap():
    s12 = load("s12_register_fixed")
    gap = [r for r in s12.register if r[1] != ("documents", "model")]
    with pytest.raises(AssertionError):
        s12.check(gap, s12.entry)

    def mutant(register, entry):  # checks that each threat has a test, not that each entry point has a threat
        assert all(test for _, _, _, test, _ in register)

    mutant(gap, s12.entry)  # passes: the mutant cannot see the forgotten channel


def test_drawn_chances_follow_the_counts():
    s10 = load("s10_uncertain")
    import numpy as np

    s10.rng = np.random.default_rng(1)
    draws = [s10.draw(("LEAF", "model obeys it", 1, 0.0))[3] for _ in range(4000)]
    assert abs(np.mean(draws) - 1 / 7) < 0.01  # Beta(1, 6) after 0 of 5
