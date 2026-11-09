"""The network, PUCT, self-play's targets and the training step, with the mutants each test must catch."""
from pathlib import Path

import numpy as np
import pytest
import torch
from lab.rl_games import ConnectK

STEPS = Path(__file__).resolve().parents[1] / "steps"
SIGN = ("float(w * player)", "float(-w * player)")
UNMASKED = ("p = torch.softmax(logits[0, moves], dim=0).numpy()", "p = torch.softmax(logits[0], dim=0)[moves].numpy()")
BACKUP = ("        n.total -= value\n", "        n.total += value\n")


def load(step="s06_loop.py", edits=()):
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


def priors_sum(ns):
    torch.manual_seed(0)
    priors, value = ns["evaluate"](ns["PolicyValueNet"](), play(ConnectK(), [4, 0, 8]))
    return sum(priors.values()), sorted(priors), value


def test_net_shapes_and_priors_over_legal_moves_only():
    ns = load()
    total, moves, value = priors_sum(ns)
    assert abs(total - 1) < 1e-6 and moves == [1, 2, 3, 5, 6, 7] and -1 <= value <= 1
    logits, v = ns["PolicyValueNet"]()(torch.zeros(5, 2, 3, 3))
    assert logits.shape == (5, 9) and v.shape == (5,)


def test_mutant_unmasked_priors_are_caught():
    assert priors_sum(load(edits=[UNMASKED]))[0] < 0.99


def win_in_one():
    """X on 0 and 4, O on 3 and 6, X to move: 8 completes the diagonal."""
    return play(ConnectK(), [0, 3, 4, 6])


def test_search_with_a_random_net_takes_a_win_in_one():
    ns = load()
    torch.manual_seed(0)
    net = ns["PolicyValueNet"]()
    game = win_in_one()
    root = ns["search"](game, lambda g: ns["evaluate"](net, g), 100)
    assert game.play(ns["best_move"](root)).winner() == 1


def test_mutant_backup_sign_misses_the_win():
    ns = load(edits=[BACKUP])
    torch.manual_seed(0)
    net = ns["PolicyValueNet"]()
    game = win_in_one()
    root = ns["search"](game, lambda g: ns["evaluate"](net, g), 100)
    assert game.play(ns["best_move"](root)).winner() != 1


def decisive_game(ns):
    torch.manual_seed(0)
    net, rng = ns["PolicyValueNet"](), np.random.default_rng(0)
    while True:
        examples, final = ns["self_play"](net, 10, rng)
        if final.winner() != 0:
            return examples, final


def test_self_play_targets_are_for_the_player_to_move():
    examples, final = decisive_game(load())
    zs = [z for _, _, z in examples]
    assert zs[-1] == 1  # the last mover won
    assert all(a == -b for a, b in zip(zs, zs[1:], strict=False))
    for planes, pi, _ in examples:
        assert abs(pi.sum() - 1) < 1e-6 and pi[planes.sum(0).ravel() > 0].sum() == 0


def test_mutant_value_from_the_wrong_side_is_caught():
    examples, _ = decisive_game(load(edits=[SIGN]))
    assert examples[-1][2] == -1


def test_root_noise_keeps_a_distribution():
    ns = load()
    torch.manual_seed(0)
    net, rng = ns["PolicyValueNet"](), np.random.default_rng(0)
    root = ns["search"](ConnectK(), lambda g: ns["evaluate"](net, g), 2, noise=(0.5, 0.25, rng))
    priors = [ch.prior for ch in root.children.values()]
    plain = [ch.prior for ch in ns["search"](ConnectK(), lambda g: ns["evaluate"](net, g), 2).children.values()]
    assert abs(sum(priors) - 1) < 1e-6 and priors != pytest.approx(plain)


def test_training_fits_a_small_set():
    ns = load()
    torch.manual_seed(0)
    net, rng = ns["PolicyValueNet"](), np.random.default_rng(0)
    examples, _ = decisive_game(ns)
    optimiser = torch.optim.Adam(net.parameters(), lr=1e-2)
    first = ns["train"](net, optimiser, examples, 1, rng, batch=len(examples))
    last = ns["train"](net, optimiser, examples, 200, rng, batch=len(examples))
    assert last[0] < 0.1 * first[0] and last[1] < first[1]


def test_improvement_is_an_expected_value():
    ns = load("s08_improve.py")
    torch.manual_seed(0)
    prior_value, visit_value = ns["improvement"](ns["PolicyValueNet"](), play(ConnectK(), [4, 0, 8]), 1000)
    assert -1 <= prior_value <= 1 and -1 <= visit_value <= 1 and visit_value > prior_value
