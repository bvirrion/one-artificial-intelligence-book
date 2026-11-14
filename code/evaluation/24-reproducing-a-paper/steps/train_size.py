"""Train one addition model of the ch. 24 family: four-digit sums, width d, 3,000 updates.
Run as a pinned subprocess by sizes.py and cached by its spec and this file's bytes."""
import json
import sys

import torch
from lab import reasoning as R
from lab.pocket import pocket_model
from lab.runcache import atomic_save, cache_dir

if __name__ == "__main__":
    torch.set_num_threads(1)
    spec = json.loads(sys.argv[1])
    data = R.make_add(200_000, spec["digits"], "direct", seed=100 + spec["seed"])
    model = pocket_model(R.TOK, d=spec["d"], T=32, seed=spec["seed"])
    R.fit(model, data, updates=spec["updates"], lr=spec["lr"], seed=spec["seed"])
    atomic_save(model.state_dict(), cache_dir() / f"{spec['stem']}.pt")
