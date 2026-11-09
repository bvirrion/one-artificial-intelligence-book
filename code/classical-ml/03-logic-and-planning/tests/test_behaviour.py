"""What the chapter claims, run from its steps, including mutants that the chapter's test must catch."""
import contextlib
import importlib.util
import io
import itertools
import random
import sys
from pathlib import Path

STEPS = Path(__file__).resolve().parents[1] / "steps"
sys.path.insert(0, str(STEPS))


def load(step):
    spec = importlib.util.spec_from_file_location(step, STEPS / f"{step}.py")
    module = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(module)
    return module


def satisfied(clauses, model):
    truth = set(model)
    return all(any(lit in truth for lit in c) for c in clauses)


def stats():
    return {"decisions": 0, "forced": 0}


def test_dpll_agrees_with_brute_force_on_random_formulas():
    brute, dp = load("s03_brute"), load("s04_dpll")
    rng = random.Random(0)
    for _ in range(200):
        n = rng.randint(3, 7)
        clauses = [[v if rng.random() < 0.5 else -v for v in rng.sample(range(1, n + 1), 3)] for _ in range(rng.randint(1, 30))]
        found = dp.dpll(clauses, stats())
        assert (found is not None) == (brute.brute(n, clauses)[0] is not None)
        if found is not None:
            assert satisfied(clauses, found)


def test_mutant_simplify_that_keeps_the_negated_literal_is_caught():
    dp = load("s04_dpll")

    def broken(clauses, literal):
        return [c for c in clauses if literal not in c]

    original = dp.simplify
    dp.simplify = broken
    clauses = [[1, 2], [-1, 2], [1, -2], [-1, -2]]
    assert dp.dpll(clauses, stats()) is not None  # the broken one claims a solution
    dp.simplify = original
    assert dp.dpll(clauses, stats()) is None


def test_entailment_on_a_known_pair():
    m = load("s02_entails")
    assert m.entails(["p"], ("or", "p", "q"))[0]
    assert not m.entails([("or", "p", "q")], "p")[0]


def test_pigeonhole_is_unsatisfiable_and_has_the_right_shape():
    m, dp = load("s06_pigeonhole"), load("s04_dpll")
    for holes in (2, 3, 4, 5):
        clauses = m.pigeonhole(holes)
        assert dp.dpll(clauses, stats()) is None
        assert len(clauses) == holes + 1 + holes * (holes + 1) * holes // 2
    # with one pigeon fewer there is a solution: remove the last pigeon's clause and its variables
    clauses = [c for c in m.pigeonhole(3) if not (len(c) == 3 and c[0] == 10)]
    assert dp.dpll(clauses, stats()) is not None


def test_blocks_plan_is_optimal_and_replays():
    m = load("s08_blocks")
    actions = m.make_actions(m.BLOCKS)
    plan, _ = m.forward_search(m.START, m.GOAL, actions)
    assert len(plan) == 3
    assert m.execute(plan, m.START, m.GOAL, actions) == "ok"
    assert m.execute(plan[:2], m.START, m.GOAL, actions) != "ok"
    assert m.execute(list(reversed(plan)), m.START, m.GOAL, actions) != "ok"


def test_mutant_no_delete_passes_a_length_test_and_fails_in_execution():
    m = load("s08_blocks")
    actions = m.make_actions(m.BLOCKS)
    broken = [m.Action(a.name, a.pre, a.add, frozenset()) for a in actions]
    plan, _ = m.forward_search(m.START, m.GOAL, broken)
    assert len(plan) == 3
    assert m.execute(plan, m.START, m.GOAL, actions) != "ok"


def test_sat_plan_is_real_at_the_optimal_horizon_and_impossible_below():
    m, b = load("s10_encode"), load("s08_blocks")
    actions = b.make_actions(b.BLOCKS)
    assert m.plan_with(b.START, b.GOAL, actions, 2)[0] is None
    plan = m.plan_with(b.START, b.GOAL, actions, 3)[0]
    assert b.execute(plan, b.START, b.GOAL, actions) == "ok"


def test_mutant_no_frame_is_caught_by_execution():
    m, b = load("s10_encode"), load("s08_blocks")
    actions = b.make_actions(b.BLOCKS)
    plan = m.plan_with(b.START, b.GOAL, actions, 1, frame_axioms=False)[0]
    assert plan is not None
    assert b.execute(plan, b.START, b.GOAL, actions) != "ok"


def test_at_most_one_action_per_step_in_every_model():
    m, b = load("s10_encode"), load("s08_blocks")
    actions = b.make_actions(b.BLOCKS)
    clauses, number = m.encode(b.START, b.GOAL, actions, 3)
    model = m.dpll(clauses, stats())
    for t in range(3):
        assert sum(number[(a.name, t)] in model for a in actions) == 1
    pairs = list(itertools.combinations(actions, 2))
    assert len(pairs) == len(actions) * (len(actions) - 1) // 2
