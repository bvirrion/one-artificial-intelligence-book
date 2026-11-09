"""The games, the solver, playouts, the tree's backup and its handling of finished games, with the mutants each test
must catch."""
from pathlib import Path

import numpy as np
import pytest
from lab.rl_games import ConnectK, move_values, solve

STEPS = Path(__file__).resolve().parents[1] / "steps"


def load(step, edits=()):
    """A step's definitions: its text above its last block, with edits."""
    text = (STEPS / step).read_text(encoding="utf8").rsplit("\n\n\n", 1)[0]
    for old, new in edits:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    names = {"__file__": str(STEPS / step)}
    exec(text, names)
    return names


def play(game, moves):
    for m in moves:
        game = game.play(m)
    return game


def test_rows_columns_and_diagonals_win_and_a_full_board_draws():
    assert play(ConnectK(), [0, 3, 1, 4, 2]).winner() == 1
    assert play(ConnectK(), [0, 1, 3, 2, 6]).winner() == 1
    assert play(ConnectK(), [1, 0, 2, 4, 3, 8]).winner() == -1
    assert play(ConnectK(), [0, 1, 2, 4, 3, 5, 7, 6, 8]).winner() == 0
    assert play(ConnectK(), [0, 1]).winner() is None


def test_gravity_stacks_stones_and_full_columns_are_illegal():
    game = play(ConnectK(4, 5, 4, gravity=True), [2, 2, 2, 2])
    assert game.board[2::5] == (-1, 1, -1, 1) and 2 not in game.legal()
    assert play(ConnectK(4, 5, 4, gravity=True), [0, 1, 0, 1, 0, 1, 0]).winner() == 1


def test_the_key_encodes_the_board():
    a, b = play(ConnectK(), [0, 4, 8]), play(ConnectK(), [8, 4, 0])
    assert a.key == b.key and a.board == b.board and a.key != play(ConnectK(), [0, 8, 4]).key


def test_the_solver_knows_tic_tac_toe():
    assert solve(ConnectK()) == 0
    assert move_values(play(ConnectK(), [4, 0, 8])) == {1: -1, 2: 0, 3: -1, 5: -1, 6: 0, 7: -1}
    assert solve(play(ConnectK(), [0, 3, 1, 4])) == 1  # X to move completes the top row


def test_playouts_end_the_game():
    ns = load("s02_flat.py")
    rng = np.random.default_rng(0)
    assert {ns["playout"](ConnectK(), rng) for _ in range(200)} == {-1, 0, 1}


def test_the_search_takes_a_win_in_one():
    ns = load("s05_search.py")
    game = play(ConnectK(), [0, 3, 1, 4])  # X wins at 2; O threatens 5
    move, root = ns["mcts"](game, 300, np.random.default_rng(0))
    assert move == 2 and root.children[2].total / root.children[2].visits == pytest.approx(1.0)


def test_mutant_backup_with_the_wrong_sign_is_caught():
    ns = load("s05_search.py", [("node.total += 0.5 + 0.5 * winner * -node.game.player",
                                 "node.total += 0.5 + 0.5 * winner * node.game.player")])
    move, _ = ns["mcts"](play(ConnectK(), [0, 3, 1, 4]), 300, np.random.default_rng(0))
    assert move != 2


def test_the_search_returns_from_a_position_one_move_from_the_end():
    ns = load("s05_search.py")
    game = play(ConnectK(), [0, 1, 2, 4, 3, 5, 7, 6])  # one cell left
    assert ns["mcts"](game, 20, np.random.default_rng(0))[0] == 8


def test_mutant_selection_into_a_finished_game_is_caught():
    ns = load("s05_search.py", [("while not node.untried and node.children:", "while not node.untried:")])
    with pytest.raises(ValueError):
        ns["mcts"](play(ConnectK(), [0, 1, 2, 4, 3, 5, 7, 6]), 20, np.random.default_rng(0))


def test_flat_monte_carlo_converges_to_the_random_play_value():
    ns = load("s03_limit.py")
    game = play(ConnectK(), [6, 8])
    _, scores = ns["flat_monte_carlo"](game, 7 * 3000, np.random.default_rng(0))
    for m, s in scores.items():
        assert s == pytest.approx(-ns["random_value"](game.play(m)), abs=0.04)


def test_the_balance_of_ucb_predicts_the_visits():
    ns = load("s05_search.py")
    _, root = ns["mcts"](play(ConnectK(), [4, 0, 8]), 1000, np.random.default_rng(0))
    best = max(root.children.values(), key=lambda ch: ch.visits)
    width = np.sqrt(2 * np.log(1000) / best.visits)
    for ch in root.children.values():
        if ch is not best and ch.visits < 200:
            gap = best.total / best.visits - ch.total / ch.visits
            assert abs(2 * np.log(1000) / (gap + width) ** 2 - ch.visits) < 0.1 * ch.visits
