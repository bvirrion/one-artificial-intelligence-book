import json
import sys
from pathlib import Path

import torch
from lab.runcache import ROOT, cache_dir, cached_run, fingerprint
from s01_design import CHAPTER_24, COUNTS, HEADER, curve, encode, labels, show
from s02_matrix import encoder
from s07_supervised import supervised

STEPS = Path(__file__).resolve().parent
RUN = STEPS.parent / "project_run.py"
REUSED = [CHAPTER_24 / f"{m}.py" for m in ("s01_views", "s02_matrix", "s03_infonce",
                                            "s04_train", "s07_supervised")]
SCRATCH = {"trainer": "s03_scratch:scratch", "steps": 1_000, "lr": 3e-3}


def scratch(config):
    """A random encoder trained on the n labelled images alone, with chapter 24's views."""
    (x, y), f = labels(config["n"], config["seed"]), encoder(3, config["seed"])
    return f, supervised(f, None, x, y, config["steps"], lr=config["lr"], seed=config["seed"])


def trained(**config):
    """A run's encoder and record from the lab cache, running it first if needed."""
    mine = sorted({"s01_design", "s03_scratch", config["trainer"].split(":")[0]})
    files = [RUN, *(STEPS / f"{m}.py" for m in mine), *REUSED, ROOT / "code/lab/probe.py"]
    stem = f"dl26-{fingerprint(*files, sorted(config.items()))}"
    cached_run(stem, [sys.executable, str(RUN), stem, json.dumps(config)])
    f = encoder()
    f.load_state_dict(torch.load(cache_dir() / f"{stem}.pt", weights_only=True))  # tensors
    return f.eval(), json.loads((cache_dir() / f"{stem}.json").read_text())


def from_scratch(n, seed):
    """Features from the encoder trained on the n labels of this seed."""
    return encode(trained(**SCRATCH, n=n, seed=seed)[0])


if __name__ == "__main__":
    print(HEADER)
    show("supervised from scratch", curve(from_scratch))
    seconds = [trained(**SCRATCH, n=n, seed=0)[1]["seconds"] for n in COUNTS]
    print("seconds per run, seed 0: " + ", ".join(f"{s:.0f}" for s in seconds))
