"""Exercise 5: what DAgger's labels say. 100 new starts, driven twice: by the controller
with the demonstrations' noise, and by the policy as in DAgger's first round, the
controller kept in step either way. At each decision where the hand is low behind the
block and touching it, is the controller's label a push? It pushes only once it has
passed within 2 cm of its contact point on the way in, so its label depends on the path
that led here, which the picture does not show (not cached: about five minutes)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import cell  # noqa: E402
import controller  # noqa: E402
import numpy as np  # noqa: E402
import policy  # noqa: E402
import torch  # noqa: E402

pol = policy.trained()
for driver in ("controller", "policy"):
    starts = [cell.Start(500_000 + k) for k in range(100)]        # DAgger's first round
    cells, expert, queue = [cell.Cell(s) for s in starts], controller.Controller(100), {}
    g, rng = torch.Generator().manual_seed(0), np.random.default_rng(0)
    touching = pushing = 0
    for _ in range(cell.STEPS):
        states = np.stack([c.state() for c in cells])
        label = expert.act(states)
        hand, block, mark = states[:, :2], states[:, 4], states[:, 6]
        d = np.sign(mark - block)
        lead = (block - hand[:, 0]) * d
        here = ((lead > 0) & (lead < controller.HALF + controller.RADIUS + 0.01)
                & (hand[:, 1] < controller.CLEAR - 0.02) & (np.abs(mark - block) > cell.TOL))
        touching += here.sum()
        pushing += (here & expert.engaged).sum()
        if driver == "controller":
            act = label + rng.normal(0, 0.1, label.shape)
        else:
            ask = [i for i in range(100) if not queue.get(i)]
            if ask:
                obs = [cells[i].observe() for i in ask]
                chunk = pol.chunk(np.stack([o[0] for o in obs]),
                                  np.stack([o[1] for o in obs]).astype(np.float32), g)
                for i, c in zip(ask, chunk, strict=True):
                    queue[i] = list(c[:policy.EXECUTE])
            act = np.array([queue[i].pop(0) for i in range(100)])
        for c, a in zip(cells, act, strict=True):
            c.act(a)
    print(f"driven by the {driver:10s}: {touching:5d} decisions touching the block from "
          f"behind; labelled a push {pushing / touching:.0%}")
