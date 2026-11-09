"""The trained networks of chapter 25, once each.

Run by lab.runcache.cached_run through steps/s02_simsiam.trained, never by hand:
python siamese_run.py STEM CONFIG writes STEM.pt (every network's weights) and STEM.json (losses,
the collapse detector and the probe along the way, seconds) into the lab cache. CONFIG names its
trainer as module:function, the module being a step; the trainer returns its networks and losses.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "steps"))

from lab.runcache import atomic_json, atomic_save, cache_dir  # noqa: E402


def main(stem, config):
    import torch
    from s01_detector import spread
    from s01_views import textures
    from s04_train import find
    from s05_probe import probe

    x, _ = textures(10_000, seed=0)
    fixed, _ = textures(500, seed=5)
    spreads, probes = [], []

    def monitor(step, f, g):
        """The collapse detector every `every` steps, the probe every `probe_every`."""
        if step % config["every"] == 0:
            f.eval(), g.eval()
            with torch.no_grad():
                spreads.append([step, spread(g(f(fixed)))])
            if step % config["probe_every"] == 0:
                probes.append([step, probe(f)])
            f.train(), g.train()

    start = time.perf_counter()
    nets, losses = find(config["trainer"])(config, x, monitor)
    seconds = time.perf_counter() - start
    atomic_save({name: net.state_dict() for name, net in nets.items()}, cache_dir() / f"{stem}.pt")
    atomic_json({"config": config, "losses": losses, "spreads": spreads, "probes": probes,
                 "seconds": seconds}, cache_dir() / f"{stem}.json")


if __name__ == "__main__":
    main(sys.argv[1], json.loads(sys.argv[2]))
