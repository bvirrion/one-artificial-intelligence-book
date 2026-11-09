"""Exercise 5: priors from a softmax over all nine cells, occupied ones included, instead of over the legal moves."""
import numpy as np
from _load import load

ns = load("s09_noise.py")
positions = ns["test_positions"](100)
OLD, NEW = "p = torch.softmax(logits[0, moves], dim=0).numpy()", "p = torch.softmax(logits[0], dim=0)[moves].numpy()"
for label, change in (("masked", ()), ("unmasked", (OLD, NEW))):
    ns["torch"].manual_seed(0)
    random_net = ns["PolicyValueNet"]()
    net, log = ns["trained"](0, *change)
    for name, n in (("random net", random_net), ("trained net", net)):
        logits = [n(ns["torch"].from_numpy(g.encode())[None])[0][0].detach() for g in positions]
        mass = np.mean([float(ns["torch"].softmax(lg, 0)[g.legal()].sum()) for lg, g in zip(logits, positions,
                                                                                               strict=True)])
        print(f"{label:8s} {name:11s}: a softmax over all nine cells puts {mass:.2f} on the legal moves, on average")
    print(f"{label:8s}: wrong in {log[-1][3]:.0%} raw, {log[-1][4]:.0%} with search")
