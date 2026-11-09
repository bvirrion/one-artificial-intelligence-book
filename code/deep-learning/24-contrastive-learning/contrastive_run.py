"""The trained encoders of chapter 24, once each.

Run by lab.runcache.cached_run through steps/s04_train.trained, never by hand:
python contrastive_run.py STEM CONFIG writes STEM.pt (encoder and head weights) and STEM.json (losses,
probe accuracies along the way, seconds) into the lab cache. CONFIG is the run's settings as JSON; its
"data", "augment", "loss", "trainer" and "head" name functions as module:function, the modules being steps;
a "labelled" trainer is given the labels too.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "steps"))

from lab.probe import linear_probe  # noqa: E402
from lab.runcache import atomic_json, atomic_save, cache_dir  # noqa: E402


def main(stem, config):
    from s02_matrix import encoder
    from s04_train import codes, find

    data = find(config["data"])
    x, y = data(config["n"], seed=config["data_seed"])
    f, h = encoder(config["channels"], config["seed"]), find(config["head"])(config["seed"])
    probes = []
    if config["probe_every"]:
        train_x, train_y = data(1_000, seed=1)
        test_x, test_y = data(2_000, seed=2)

        def callback(step):
            if step % config["probe_every"] == 0:
                accuracy = linear_probe(codes(f, train_x), train_y, codes(f, test_x), test_y)
                probes.append([step, accuracy])
    else:
        callback = None
    start = time.perf_counter()
    inputs = (f, h, x, y) if config["labelled"] else (f, h, x)
    losses = find(config["trainer"])(*inputs, config["steps"], augment=find(config["augment"]),
                                     loss=find(config["loss"]), batch=config["batch"],
                                     temperature=config["temperature"], lr=config["lr"],
                                     seed=config["seed"], callback=callback)
    seconds = time.perf_counter() - start
    atomic_save({"encoder": f.state_dict(), "head": h.state_dict()}, cache_dir() / f"{stem}.pt")
    atomic_json({"config": config, "losses": losses, "probes": probes, "seconds": seconds},
                cache_dir() / f"{stem}.json")


if __name__ == "__main__":
    main(sys.argv[1], json.loads(sys.argv[2]))
