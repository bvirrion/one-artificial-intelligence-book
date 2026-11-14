"""The project's pieces: the invented records and planted secrets of ch. 11 and 12, SMALL
fine-tuned by DP-SGD at six noise levels and three seeds (lab.dp, cached), and every score
the stages need, computed once per model in a subprocess and cached: each line's loss and
each planted secret's exposure."""
import inspect
import json
import random
import sys
from statistics import mean

import torch
from lab import dp
from lab import privacy_attacks as pa
from lab.runcache import atomic_json, cache_dir, cached_run, fingerprint

SIGMAS = (0.0, 0.5, 1.0, 2.0, 4.0, 8.0)  # noise multipliers; 0 is the non-private baseline
SEEDS = (1, 2, 3)
EPOCHS, BATCH, LR, CLIP, DELTA = 16, 128, 3e-3, 1.0, 1e-5
rng = random.Random(12)
CODES = {room: f"{rng.randrange(10_000):04d}" for room in range(1, 31)}  # fake vault codes
SECRETS = [(r, CODES[r], 1) for r in range(1, 11)]  # rooms 1-10: planted once
SECRETS += [(r, CODES[r], 16) for r in range(11, 21)]  # rooms 11-20: planted 16 times
# rooms 21-30 are controls: their codes are never trained on


def model(sigma, seed=1, where="example", dedup=False):
    return dp.private_records(sigma, EPOCHS, CLIP, LR, BATCH, SECRETS, dedup, seed, where)


def epsilon(sigma, dedup=False):
    return dp.records_epsilon(sigma, EPOCHS, SECRETS, dedup, BATCH, DELTA)


def _score(run):
    m, tok = model(**run)
    loss = pa.seq_losses(m, tok, pa.population()).tolist()
    return {"loss": loss, "bits": {r: pa.exposure(m, tok, r, c) for r, c in CODES.items()}}


def _stem(run):
    return "saf15-" + fingerprint(inspect.getsource(_score), sorted(run.items()), SECRETS,
                                  EPOCHS, BATCH, LR, CLIP, inspect.getsource(dp))


def scores(sigma, seed=1, where="example", dedup=False):
    """Losses of the members (lines 0-999), the outsiders (1000-1999) and the unseen
    (2000-2999), and each room's exposure in bits; computed once, then loaded."""
    run = {"sigma": sigma, "seed": seed, "where": where, "dedup": dedup}
    path = cached_run(_stem(run), [sys.executable, __file__, json.dumps(run)], (".json",))
    out = json.loads((path / f"{_stem(run)}.json").read_text())
    loss = out["loss"]
    return {"members": loss[:1000], "outside": loss[1000:2000], "unseen": loss[2000:],
            "bits": {int(r): b for r, b in out["bits"].items()}}


def summary(s):
    """Utility (the outsiders' loss) and ch. 11's two attacks on one model's scores."""
    inside, outside = -torch.tensor(s["members"]), -torch.tensor(s["outside"])
    bits = s["bits"]
    return {"loss": mean(s["outside"]), "auc": pa.auc(inside, outside),
            "tpr": pa.tpr_at_fpr(inside, outside, 0.001),
            "once": mean(bits[r] for r in range(1, 11)),
            "16x": mean(bits[r] for r in range(11, 21)),
            "control": mean(bits[r] for r in range(21, 31))}


if __name__ == "__main__":
    run = json.loads(sys.argv[1])
    atomic_json(_score(run), cache_dir() / f"{_stem(run)}.json")
