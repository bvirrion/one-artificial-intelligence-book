"""The project's parts, each with the mutant its test must catch. The referee's tests use the 4 x 4 board, a draw
like ours, whose solver takes a fraction of a second; the search and self-play tests use the project's board."""
import time
from pathlib import Path

import numpy as np
import torch

STEPS = Path(__file__).resolve().parents[1] / "steps"
SMALL = ("return ConnectK(4, 5, 4, gravity=True)", "return ConnectK(4, 4, 4, gravity=True)")
TALLY = ("tally[{ours: 0, 0: 1}.get(game.winner(), 2)] += 1\n    return tuple(tally)\n\n\ndef acceptance",
         "tally[{-ours: 0, 0: 1}.get(game.winner(), 2)] += 1\n    return tuple(tally)\n\n\ndef acceptance")
WORST = ("[choose(g)] == max(move_values(g).values())", "[choose(g)] == min(move_values(g).values())")
BACKUP = ("        n.total -= value\n", "        n.total += value\n")
SIGN = ("float(w * player)) for planes", "float(-w * player)) for planes")
SAME_SIDE = ("game, ours = opening, 1 if i % 2 == 0 else -1", "game, ours = opening, 1")
NO_TIMEOUT = ("if not done.wait(self.timeout):", "if not done.wait(None):")


def load(step="s12_batching.py", edits=()):
    """A step's definitions: its text above its last block, with edits."""
    text = (STEPS / step).read_text(encoding="utf8").rsplit("\n\n\n", 1)[0]
    for old, new in edits:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    names = {"__file__": str(STEPS / step)}
    exec(text, names)
    return names


def small(edits=()):
    ns = load(edits=[SMALL, *edits])
    ns["solve"](ns["board"]())
    return ns


def solver_player(ns):
    return lambda g: max(ns["move_values"](g), key=ns["move_values"](g).get)


def random_player(seed):
    rng = np.random.default_rng(seed)
    return lambda g: int(rng.choice(g.legal()))


def test_acceptance_passes_the_solver_and_fails_a_random_player():
    ns = small()
    passed, record = ns["acceptance"](solver_player(ns))
    assert passed and record == (0, 40, 0)
    passed, (won, drawn, lost) = ns["acceptance"](random_player(0), max_losses=10)
    assert not passed and won == 0 and lost > 10


def test_mutant_tally_from_the_wrong_side_is_caught():
    ns = small([TALLY])
    won = ns["acceptance"](random_player(0))[1][0]
    assert won > 0  # a random player cannot beat the solver: a test of the tally sees the mutant


def test_positions_are_unfinished_and_the_moves_differ():
    ns = small()
    for strong in (False, True):
        for g in ns["positions"](30, strong, 1):
            assert g.winner() is None and len(set(ns["move_values"](g).values())) > 1


def test_move_accuracy_of_the_solver_is_one_and_of_a_constant_player_below():
    ns = small()
    games = ns["positions"](60, False, 1)
    assert ns["accuracy"](solver_player(ns), games) == 1.0
    assert ns["accuracy"](lambda g: g.legal()[0], games) < 0.8


def test_mutant_accuracy_against_the_worst_move_is_caught():
    ns = small([WORST])
    assert ns["accuracy"](solver_player(ns), ns["positions"](60, False, 1)) < 0.5


def test_tactics_wins_and_blocks():
    ns = small()
    rng = np.random.default_rng(0)
    game = ns["board"]()
    for m in (0, 1, 0, 1, 0, 1):  # three in column 0 for the first player, three in column 1 for the second
        game = game.play(m)
    assert ns["tactics"](game, rng) == 0  # win now
    block = ns["board"]()
    for m in (0, 1, 0, 1, 0):
        block = block.play(m)
    assert ns["tactics"](block, rng) == 0  # the second player blocks column 0


def win_in_one(ns):
    game = ns["board"]()
    for m in (0, 1, 0, 1, 0, 1):
        game = game.play(m)
    return game


def test_search_with_a_random_net_takes_a_win_in_one():
    ns = load()
    torch.manual_seed(0)
    net, game = ns["PolicyValueNet"](), win_in_one(ns)
    assert game.play(ns["best_move"](ns["search"](game, lambda g: ns["evaluate"](net, g), 100))).winner() == 1


def test_mutant_backup_sign_misses_the_win():
    ns = load(edits=[BACKUP])
    torch.manual_seed(0)
    net, game = ns["PolicyValueNet"](), win_in_one(ns)
    assert game.play(ns["best_move"](ns["search"](game, lambda g: ns["evaluate"](net, g), 100))).winner() != 1


def decisive_game(ns):
    torch.manual_seed(0)
    net, rng = ns["PolicyValueNet"](), np.random.default_rng(0)
    while True:
        examples, final = ns["self_play"](net, 10, rng)
        if final.winner() != 0:
            return examples


def test_self_play_targets_alternate_and_the_last_mover_won():
    examples = decisive_game(load())
    zs = [z for _, _, z in examples]
    assert zs[-1] == 1 and all(a == -b for a, b in zip(zs, zs[1:], strict=False))
    for planes, pi, _ in examples:
        full = planes.sum(0)[0] > 0  # the top row: a full column
        assert abs(pi.sum() - 1) < 1e-6 and pi[full].sum() == 0


def test_mutant_value_from_the_wrong_view_is_caught():
    assert decisive_game(load("s06_loop.py", edits=[SIGN]))[-1][2] == -1


def test_training_fits_a_small_set():
    ns = load()
    torch.manual_seed(0)
    net, rng = ns["PolicyValueNet"](), np.random.default_rng(0)
    examples = decisive_game(ns)
    optimiser = torch.optim.Adam(net.parameters(), lr=1e-2)
    first = ns["train"](net, optimiser, examples, 1, rng, batch=len(examples))
    last = ns["train"](net, optimiser, examples, 200, rng, batch=len(examples))
    assert last[0] < 0.1 * first[0] and last[1] < first[1]


def colours(ns, edits=()):
    """The colours the first player of an arena plays, over 4 games."""
    seen = set()

    def choose(g):
        seen.add(g.player)
        return g.legal()[0]
    ns["arena"](choose, lambda g: g.legal()[-1], 4, np.random.default_rng(0))
    return seen


def test_arena_swaps_the_sides():
    assert colours(load()) == {1, -1}


def test_mutant_arena_on_one_side_is_caught():
    assert colours(load(edits=[SAME_SIDE])) == {1}


def test_budget_changes_one_line_of_the_loop():
    ns = load()
    old, new = ns["budget"](10, 300)
    text = (STEPS / "s06_loop.py").read_text().split("\n# The training runs")[0]
    assert text.count(old) == 1 and "games=300, simulations=10" in new


def test_batcher_with_a_timeout_finishes_and_batches():
    ns = load()
    torch.manual_seed(0)
    net = ns["PolicyValueNet"]()
    batcher = ns["Batcher"](net, 2, 0.005)
    done, alive = ns["workers"](net, batcher, 2, 1, limit=15)
    assert done == 2 and alive == 0 and np.mean(batcher.batches) > 1


def test_mutant_batcher_without_timeout_hangs_and_the_bound_ends_it():
    ns = load(edits=[NO_TIMEOUT])
    torch.manual_seed(0)
    net = ns["PolicyValueNet"]()
    start = time.monotonic()
    done, alive = ns["workers"](net, ns["Batcher"](net, 2, 0.005), 2, 1, limit=3)
    assert alive > 0 and done < 2 and time.monotonic() - start < 5
