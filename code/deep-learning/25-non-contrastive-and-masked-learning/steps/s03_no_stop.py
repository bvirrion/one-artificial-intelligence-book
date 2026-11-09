import torch
from s01_detector import spread
from s01_views import textures
from s02_simsiam import networks

RUNS = {"with the stop-gradient": {}, "without it": {"stop": False},
        "without it, BN on output": {"stop": False, "output_bn": True}}

if __name__ == "__main__":
    fixed, _ = textures(500, seed=5)
    print("                          loss    spread   unnormalised spread   probe")
    for name, changes in RUNS.items():
        f, g, record = networks(**changes)
        with torch.no_grad():
            z = g(f(fixed))
        loss = sum(record["losses"][-25:]) / 25
        raw, probe = z.std(0).mean(), record["probes"][-1][1]
        print(f"{name:25s} {loss:6.3f}   {spread(z):.4f}   {raw:19.3f}   {probe:.3f}")
