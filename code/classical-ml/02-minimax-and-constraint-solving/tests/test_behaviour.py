"""What the chapter claims, run from its steps, including mutants that the chapter's test must catch."""
import contextlib
import importlib.util
import io
import random
from pathlib import Path

STEPS = Path(__file__).resolve().parents[1] / "steps"


def load(step):
    spec = importlib.util.spec_from_file_location(step, STEPS / f"{step}.py")
    module = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(module)
    return module


def all_positions():
    m = load("s10_stale")
    memo = {}
    positions = m.reachable()
    for board, player in positions.items():
        m.truth(board, player, memo)
    return m, positions, memo


def test_negamax_agrees_with_minimax_on_some_positions():
    mini, nega = load("s02_minimax"), load("s03_negamax")
    for board, player, sign in (("X........", "O", -1), ("XO.......", "X", 1), ("XO.X.....", "O", -1)):
        assert mini.minimax(board, player) == sign * nega.negamax(board, player)


def test_alpha_beta_value_is_the_truth_everywhere():
    m, positions, memo = all_positions()
    ab = load("s04_alpha_beta")
    for board, player in positions.items():
        assert ab.negamax(board, player, -2, 2) == memo[board]


def test_table_with_flags_is_right_on_every_exact_entry_and_never_loses():
    m, _, memo = all_positions()
    good = load("s05_table")
    good.table.clear()
    good.negamax("." * 9, "X", -2, 2)
    entries = good.table.items()
    assert all(value == memo[b] for b, (value, kind) in entries if kind == "exact")
    assert all(value <= memo[b] for b, (value, kind) in entries if kind == "at least")
    assert all(value >= memo[b] for b, (value, kind) in entries if kind == "at most")
    m.negamax, m.table = good.negamax, good.table
    assert m.score_against_perfect("O", memo)["loss"] == 0
    assert m.score_against_perfect("X", memo)["loss"] == 0


def test_mutant_stale_table_is_caught_only_below_the_root():
    m, _, memo = all_positions()
    assert m.negamax("." * 9, "X", -2, 2) == memo["." * 9]
    assert sum(value != memo[b] for b, (value, _) in m.table.items()) > 0
    assert m.score_against_perfect("O", memo)["loss"] > 0


def test_mutant_swapped_window_is_loud():
    ab = load("s04_alpha_beta")

    def swapped(board, player, alpha, beta):
        if ab.winner(board):
            return -1
        if not ab.moves(board):
            return 0
        best = -2
        for i in ab.moves(board):
            value = -swapped(ab.play(board, i, player), ab.other(player), -alpha, -beta)
            best = max(best, value)
            alpha = max(alpha, value)
            if alpha >= beta:
                break
        return best

    assert swapped("." * 9, "X", -2, 2) != 0


def test_small_tree_pruned_leaves_cannot_matter():
    m = load("s06_small_tree")
    rng = random.Random(0)
    for _ in range(100):
        tree = [[4, 7, 5], [3, rng.randint(-50, 50), rng.randint(-50, 50)], [6, 2, rng.randint(-50, 2)]]
        with contextlib.redirect_stdout(io.StringIO()):
            assert m.max_of_mins(tree)[0] == 4


def test_ordering_keeps_values_and_saves_nodes():
    m = load("s08_ordering")
    board, player = m.random_position(1)
    centre = sorted(range(m.COLS), key=lambda c: abs(c - 2.5))
    values, counts = [], []
    for order, sort_by_score in ((list(range(m.COLS)), False), (centre, False), (centre, True)):
        m.ORDER[:] = order
        m.SORT_BY_SCORE = sort_by_score
        m.nodes = 0
        values.append(m.search(board, player, 4)[0])
        counts.append(m.nodes)
    assert len(set(values)) == 1
    assert counts[2] < counts[0]


def is_solution(queens, n):
    return sorted(queens) == list(range(n)) and all(
        abs(queens[a] - queens[b]) != b - a for a in range(n) for b in range(a + 1, n)
    )


def test_solvers_return_real_solutions():
    for step in ("s11_queens", "s12_forward", "s13_smallest"):
        m = load(step)
        for n in (4, 6, 8, 12):
            assert is_solution(m.solve(n)[0], n), (step, n)


def test_mutant_forward_checking_without_the_diagonal_is_caught():
    source = (STEPS / "s12_forward.py").read_text(encoding="utf8")
    broken = source.replace(" and abs(c - col) != r - row", "")
    assert broken != source
    scope = {"__name__": "broken"}
    exec(broken, scope)
    assert not is_solution(scope["solve"](8)[0], 8)


def test_smallest_needs_the_absolute_row_difference():
    source = (STEPS / "s13_smallest.py").read_text(encoding="utf8")
    broken = source.replace("abs(c - col) != abs(r - row)", "abs(c - col) != r - row")
    assert broken != source
    scope = {"__name__": "broken"}
    exec(broken, scope)
    bad = sum(not is_solution(scope["solve"](n)[0], n) for n in (8, 12, 16, 20))
    assert bad > 0


def test_ac3_colours_the_map_and_keeps_neighbours_different():
    m = load("s14_ac3")
    domains = {r: set(m.COLOURS) for r in m.NEIGHBOURS}
    domains["A"], domains["B"] = {"red"}, {"green"}
    assert m.ac3(domains)[0]
    assert all(len(d) == 1 for d in domains.values())
    for x in m.NEIGHBOURS:
        for y in m.NEIGHBOURS[x]:
            assert domains[x] != domains[y]
