"""Exercise 4: TRPO with a sign error in conjugate gradient: s = s - alpha d. Ten batches, seed 0."""
from pathlib import Path

import numpy as np
import torch

names = {}
text = (Path(__file__).resolve().parents[1] / "steps/s06_trpo.py").read_text(encoding="utf8")
exec(text[:text.index("\nprint(")], names)


def wrong_cg(fvp, g, iterations=10):
    s, r = torch.zeros_like(g), g.clone()
    d, rr = r.clone(), r @ r
    for _ in range(iterations):
        fd = fvp(d)
        alpha = rr / (d @ fd)
        s, r = s - alpha * d, r - alpha * fd  # the bug: s moves against the direction
        rr, rr_old = r @ r, rr
        d = r + (rr / rr_old) * d
    return s


for name, cg in (("right", names["conjugate_gradient"]), ("sign error", wrong_cg)):
    names["conjugate_gradient"] = cg
    actor, critic = names["nets"](0)
    env, rng = names["VecCartPole"](names["ENVS"], 0), np.random.default_rng(0)
    _, kls, fractions = names["train"](actor, critic, env, env.reset(), rng, 10)
    print(f"{name:10s}: fractions of the full step taken {[float(f) for f in fractions]}; largest KL {max(kls):.4f}")
