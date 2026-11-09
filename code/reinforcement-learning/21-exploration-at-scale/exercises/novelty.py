"""Exercise 6: RND's error on the left room, trained on, and the right room, not yet, after 10, 100 and 300 steps;
then 300 steps on both rooms; and the raw bonus beside a reward of 1."""
import torch
from _load import load

ns = load("s07_rnd.py")
cells = ns["Maze"](1, 0).observe(ns["CENTRES"])
left = torch.tensor(cells[ns["CENTRES"][:, 0] < 0.45], dtype=torch.float32)
right = torch.tensor(cells[ns["CENTRES"][:, 0] > 0.45], dtype=torch.float32)
rnd = ns["RND"](121)


def train(cells, steps):
    for _ in range(steps):
        loss = rnd.error(None, None, cells).mean()
        rnd.optimiser.zero_grad()
        loss.backward()
        rnd.optimiser.step()


def show(label):
    with torch.no_grad():
        a, b = rnd.error(None, None, left).mean().item(), rnd.error(None, None, right).mean().item()
    print(f"{label:28s}: left {a:.2e}, right {b:.2e}, right / left {b / a:.3g}")


show("untrained")
done = 0
for steps in (10, 100, 300):
    train(left, steps - done)
    done = steps
    show(f"{steps} steps on the left room")
train(torch.cat([left, right]), 300)
show("then 300 steps on both")
