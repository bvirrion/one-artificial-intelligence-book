"""Exercise 8: the trap of s09, without the search for it: the solver's line after the winning move, and what
random play makes of that move."""
import numpy as np
from _load import load

ns = load("s07_four.py")
trap = ns["ConnectK"](4, 5, 4, gravity=True)
for m in (2, 1, 3, 4, 3, 3, 2):
    trap = trap.play(m)
ns["solve"](trap)
print(trap)
state, line = trap.play(3), [3]
while state.winner() is None:
    values = ns["move_values"](state)
    best = [m for m, v in values.items() if v == max(values.values())]
    move = next((m for m in best if state.play(m).winner() not in (None, 0)), best[0])
    line.append(move)
    state = state.play(move)
print(f"a line of best play from O's 3: {line}, {len(line)} moves; winner {'XO'[(1 - state.winner()) // 2]}")
print(state)
rng = np.random.default_rng(0)
results = [ns["playout"](trap.play(3), rng) for _ in range(20_000)]
print(f"20,000 random playouts after O's 3: O wins {results.count(-1) / 2e4:.1%}, X {results.count(1) / 2e4:.1%}, "
      f"draws {results.count(0) / 2e4:.1%}")
first = {m: ns["move_values"](trap.play(3).play(m)) for m in trap.play(3).legal()}
print("after O's 3, each X reply and O's winning answers: "
      + "; ".join(f"X {m}: O wins by {[a for a, v in vals.items() if v == 1]}" for m, vals in first.items()))
