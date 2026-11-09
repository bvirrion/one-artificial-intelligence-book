"""What the chapter's steps and the lab claim about budgets, optima and costs, on small made-up cases: CI checks this."""
import ast
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
from lab.accounting import parameters
from lab.gpt import GPTConfig
from lab.scaling import C1, GRIDS, GridPoint, Law, compute_optimal, flops_per_token, isoflop_minimum

HERE = Path(__file__).resolve().parents[1]
STEPS = HERE / "steps"


def defs(step, *names, **given):
    """The imports and the named functions and constants of a step, without its pipeline; `given` is set first."""
    tree = ast.parse((STEPS / step).read_text(encoding="utf8"))
    keep = [n for n in tree.body if isinstance(n, ast.Import | ast.ImportFrom)
            or (isinstance(n, ast.FunctionDef) and n.name in names)
            or (isinstance(n, ast.Assign) and any(getattr(t, "id", "") in names for t in n.targets))]
    namespace = {"__name__": "steps", **given}
    exec(compile(ast.Module(keep, []), step, "exec"), namespace)  # noqa: S102
    return namespace


def row(d, heads, blocks, tokens, loss):
    point = GridPoint(d, heads, blocks, tokens)
    return {"point": asdict(point), "parameters": parameters(GPTConfig(528, d, heads, blocks, 64))["total"],
            "tokens_seen": tokens, "held_out": loss}


def test_the_isoflop_minimum_is_the_vertex_of_an_exact_parabola_and_spends_the_budget():
    shapes = [(32, 2, 1), (48, 4, 2), (64, 4, 2), (96, 6, 3)]
    P = [row(*s, 1024, 0.0)["parameters"] for s in shapes]
    rows = [row(*s, 1024, 3.0 + 0.5 * (np.log(p) - np.log(100_000)) ** 2) for s, p in zip(shapes, P, strict=True)]
    Popt, D, loss = isoflop_minimum(rows, C1)
    assert Popt == pytest.approx(100_000, rel=1e-6) and loss == pytest.approx(3.0)
    assert flops_per_token(GridPoint(32, 2, 1, 1024)) < C1 / D < flops_per_token(GridPoint(48, 4, 2, 1024))


def test_the_minimum_at_the_edge_uses_the_edge_and_its_two_neighbours():
    shapes = [(32, 2, 1), (48, 4, 2), (64, 4, 2), (96, 6, 3)]
    rows = [row(*s, 1024, loss) for s, loss in zip(shapes, (3.0, 3.1, 3.3, 3.2), strict=True)]
    c2, c1, _ = np.polyfit(np.log([r["parameters"] for r in rows[:3]]), [3.0, 3.1, 3.3], 2)
    assert isoflop_minimum(rows, C1)[0] == pytest.approx(np.exp(-c1 / (2 * c2)))


def test_the_floor_forms_split_grows_as_b_over_a_plus_b():
    law = Law("hoffmann", dict(E=1.0, A=100.0, a=0.3, B=300.0, b=0.6), 0.0, 0)
    (P1, _), (P2, _) = compute_optimal(law, 1e18), compute_optimal(law, 1e20)
    assert np.log(P2 / P1) / np.log(100) == pytest.approx(0.6 / 0.9)


def test_the_serving_step_needs_no_tokens_at_the_optimum_beyond_its_own_and_none_below_the_floor():
    ns = defs("s11_serving.py", "law", "tokens_for")
    P0, D0 = compute_optimal(ns["law"], 5.76e23)
    target = ns["law"].predict(P0, D0)
    assert ns["tokens_for"](P0, target) == pytest.approx(D0, rel=1e-9)
    assert ns["tokens_for"](0.1 * P0, target) == float("inf")


def test_the_second_budget_reads_the_first_budgets_tokens_inside_each_run():
    first = {p.name: p.tokens for p in GRIDS["budget"]}
    for point in GRIDS["budget4"]:
        assert first[point.name] in point.evals and point.tokens > 3.9 * first[point.name]
