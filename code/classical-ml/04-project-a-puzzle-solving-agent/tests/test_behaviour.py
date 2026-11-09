"""The chapter's acceptance test, run from its steps, with mutants that it must catch."""
import contextlib
import importlib.util
import io
import random
import sys
from functools import lru_cache
from pathlib import Path

STEPS = Path(__file__).resolve().parents[1] / "steps"
sys.path.insert(0, str(STEPS))


def load(step):
    spec = importlib.util.spec_from_file_location(step, STEPS / f"{step}.py")
    module = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=1)
def table():
    return load("s03_table").exact_distances()


def test_table_has_half_of_all_arrangements():
    assert len(table()) == 181440
    assert max(table().values()) == 31


def replay(puzzle, plan):
    state = puzzle.initial()
    for action in plan:
        assert action in puzzle.actions(state)
        state = puzzle.result(state, action)
    return puzzle.is_goal(state)


def test_acceptance_two_hundred_eight_puzzles_are_optimal_and_replay():
    s1, s2 = load("s01_agent"), load("s02_eight")
    for seed in range(200):
        puzzle = s2.scramble(3, 200, seed)
        plan, _ = s1.astar(puzzle, puzzle.manhattan)
        assert len(plan) == table()[puzzle.start]
        assert replay(puzzle, plan)


def test_mutant_inflated_heuristic_fails_the_acceptance_test():
    s12 = load("s12_inflated")
    wrong, excess, _ = s12.weighted_check(table(), 2, count=50)
    assert wrong > 0 and excess > 0
    assert s12.weighted_check(table(), 1, count=50)[:2] == (0, 0)


def test_acceptance_twenty_sudokus_validate_independently():
    s10 = load("s10_sudoku")
    for seed in range(20):
        clues, grid = s10.make_puzzle(seed, 30)
        solved, _ = s10.depth_first(s10.Smallest(clues))
        answer = dict(solved)
        assert s10.valid(answer, clues)
        assert answer == grid  # unique, so it must be the grid the clues came from


def test_mutant_sudoku_checker_catches_a_changed_digit():
    s10 = load("s10_sudoku")
    clues, grid = s10.make_puzzle(1, 30)
    assert s10.valid(grid, clues)
    broken = dict(grid)
    cell = next(c for c in grid if c not in clues)
    broken[cell] = grid[cell] % 9 + 1
    assert not s10.valid(broken, clues)


def test_cnf_agrees_with_the_search():
    s10, s11 = load("s10_sudoku"), load("s11_sudoku_cnf")
    clues, grid = s10.make_puzzle(2, 30)
    model = s11.dpll(s11.encode(clues), {"decisions": 0, "forced": 0})
    assert s11.decode(model) == grid


def test_mutant_cnf_without_the_box_rule_admits_a_wrong_grid():
    s10, s11 = load("s10_sudoku"), load("s11_sudoku_cnf")
    clues, _ = s10.make_puzzle(2, 24)
    saved = list(s10.UNITS)
    s11.UNITS[:] = saved[:18]
    try:
        model = s11.dpll(s11.encode(clues), {"decisions": 0, "forced": 0})
    finally:
        s11.UNITS[:] = saved
    assert not s10.valid(s11.decode(model), clues)


def test_ida_matches_the_table_and_holds_one_path():
    s2, s8 = load("s02_eight"), load("s08_ida")
    for seed in range(30):
        puzzle = s2.scramble(3, 200, seed)
        length, stats = s8.ida(puzzle, puzzle.manhattan)
        assert length == table()[puzzle.start]
        assert stats["deepest"] <= length + 1


def test_parity_agrees_with_the_table_on_a_sample():
    s2, s4 = load("s02_eight"), load("s04_unsolvable")
    rng = random.Random(0)
    for _ in range(2000):
        tiles = rng.sample(range(9), 9)
        assert s4.solvable(s2.Sliding(3, tiles)) == (tuple(tiles) in table())


def test_pattern_database_is_admissible_on_the_eight_puzzle():
    s9 = load("s09_pattern")
    db = s9.build(3, (1, 2))
    for state, d in list(table().items())[::37]:
        assert db[s9.key(state, (1, 2))] <= d
