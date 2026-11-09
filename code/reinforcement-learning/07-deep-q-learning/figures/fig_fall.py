"""One seed's greedy net at its best check and at the end: where the cart and the pole go."""
import copy
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/reinforcement-learning" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
names = {}
exec((HERE / "steps/s09_q_honest.py").read_text(encoding="utf8").split('print("moves')[0], names)
CartPole, greedy, train = names["CartPole"], names["greedy"], names["train"]
nets = []
curve = train(0, watch=lambda t, net, buffer: nets.append(copy.deepcopy(net)))


def trace(net, seed=1000):
    env = CartPole()
    s, rows, over = env.reset(seed), [], False
    while not over:
        rows.append((s[0], s[2]))
        s, _, terminated, truncated, _ = env.step(greedy(net, s))
        over = terminated or truncated
    return np.array(rows)


best, last = trace(nets[int(np.argmax(curve))]), trace(nets[-1])
with (OUT / "fall.csv").open("w") as f:
    f.write("t,x_best,angle_best,x_last,angle_last\n")
    for t in range(0, max(len(best), len(last)), 2):
        a = (f"{best[t, 0]:.3f},{best[t, 1]:.4f}" if t < len(best) else "nan,nan")
        b = (f"{last[t, 0]:.3f},{last[t, 1]:.4f}" if t < len(last) else "nan,nan")
        f.write(f"{t},{a},{b}\n")
print(f"best check {int(np.argmax(curve)) + 1}000 moves: lasted {len(best)}; last: lasted {len(last)}")
