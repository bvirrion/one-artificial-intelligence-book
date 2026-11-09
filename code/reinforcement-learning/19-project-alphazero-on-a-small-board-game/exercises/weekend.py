"""Weekend problem: the budget split. Rates read from the captured outputs of s04 and s05, the rest measured here on
seed 0's trained net: the share of simulations that reach a finished game, the cost of training, and one tenth of an
iteration of self-play for each split, against the prediction."""
import re
import time
from pathlib import Path

import numpy as np
import torch
from _load import load

HERE = Path(__file__).resolve().parents[1]
s04 = (HERE / "outputs" / "s04_search.txt").read_text()
s05 = (HERE / "outputs" / "s05_self_play.txt").read_text()
rate = float(re.search(r"random net\s*:\s*([\d,]+) simulations", s04).group(1).replace(",", ""))
positions = int(re.search(r"(\d+) positions", s05).group(1))
seconds = float(re.search(r"(\d+) s on one core", s05).group(1))
moves = positions / 60
print(f"Part I. s04: {rate:,.0f} simulations a second; s05: {positions} positions in 60 games, {moves:.2f} a game, "
      f"in {seconds:.0f} s, so {positions * 50 / seconds:,.0f} simulations a second in self-play")

ns = load("s11_budget.py")
net = ns["trained"](0)[0]
calls = {"net": 0}


def counted(game):
    calls["net"] += 1
    return ns["evaluate"](net, game)


rng = np.random.default_rng(0)
total = 0
for _ in range(10):
    game = ns["board"]()
    while game.winner() is None:
        root = ns["search"](game, counted, 50, noise=(1.0, 0.25, rng))
        total += 50
        game = game.play(ns["best_move"](root))
print(f"in 10 games of the trained net, {calls['net']} of {total} simulations evaluate a leaf with the net: "
      f"{1 - calls['net'] / total:.0%} end in a finished game")

torch.manual_seed(0)
examples = [e for _ in range(5) for e in ns["self_play"](net, 50, np.random.default_rng(1))[0]]
optimiser = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-4)
start = time.process_time()
ns["train"](net, optimiser, examples, 200, np.random.default_rng(0))
update = time.process_time() - start
print(f"200 updates of 64 positions: {update:.2f} s")

evaluation = 200 * 50 + 40 * moves / 2 * 50 + 400  # strong set with search, 40 games (our half of the moves), raw
print(f"an evaluation every fifth iteration: about {evaluation:,.0f} net calls, {evaluation / rate:.1f} s, so "
      f"{evaluation / rate / 5:.1f} s an iteration on average")
iteration = 60 * moves * 50 / rate + update
print(f"predicted: {iteration:.1f} s an iteration, {40 * iteration:.0f} s for 40 iterations, "
      f"{40 * iteration + 8 * evaluation / rate:.0f} s with the evaluations")

print("Part II.")
for simulations, games in ((10, 300), (25, 120), (50, 60), (100, 30)):
    window = 5 * games * moves
    print(f"{simulations:3d} x {games:3d}: {games * moves:6,.0f} positions an iteration, {window:6,.0f} in the window; "
          f"each used about {200 * 64 * 5 / window:4.1f} times; smallest step of pi 1/{simulations - 1}")

net = ns["trained"](0)[0]
print("Part III. predicted against measured, one tenth of an iteration of self-play:")
for simulations, games in ((10, 30), (25, 12), (50, 6), (100, 3)):
    predicted = games * moves * simulations / rate
    rng, start = np.random.default_rng(2), time.process_time()
    made = sum(len(ns["self_play"](net, simulations, rng)[0]) for _ in range(games))
    measured = time.process_time() - start
    print(f"{simulations:3d} simulations x {games:2d} games: predicted {predicted:4.2f} s, measured {measured:4.2f} s; "
          f"{made} positions, {made / games:.1f} a game")

strong = [0.72, 0.80, 0.79]  # s10: the three seeds of 50 x 60, net with 50 simulations, strong set
sd = float(np.std(strong, ddof=1))
for n in (3, 5, 10):
    print(f"{n:2d} seeds a split: standard error of a difference of two means {sd * (2 / n) ** 0.5:.3f} "
          f"(seed-to-seed standard deviation {sd:.3f})")
print(f"five seeds of four splits at about 7 minutes a run: {5 * 4 * 7} minutes")

print("Part IV.")
for factor in (1, 8, 64):
    print(f"a net {factor:2d} times as costly an evaluation: {60 * moves * 50 * factor / rate + update:7.1f} s an "
          "iteration of 60 games at 50 simulations")
budget = 300
for simulations in (10, 25, 50, 100, 200):
    games = (budget / 40 - update) * rate / (moves * simulations)
    print(f"5 minutes for 40 iterations at {simulations:3d} simulations: {games:5.1f} games an iteration")
