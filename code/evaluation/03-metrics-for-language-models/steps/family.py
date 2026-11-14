"""One addition model, four-digit sums, width 48, trained once for 3,000 updates with its
weights kept every 100: the checkpoints of ch. 3's jump. It trains in a pinned subprocess
and is cached (lab.runcache), about 35 s cold."""

import json
import sys
from pathlib import Path

import torch
from lab import reasoning as R
from lab.pocket import pocket_model
from lab.runcache import atomic_save, cache_dir, cached_run, fingerprint

SPEC = {"digits": 4, "d": 48, "updates": 3000, "every": 100, "lr": 1e-3, "seed": 1}
STEM = "ev03-add-" + fingerprint(
    Path(__file__), R._code(), sorted(SPEC.items()), torch.__version__
)
CHECKPOINTS = list(range(SPEC["every"], SPEC["updates"] + 1, SPEC["every"]))


def model_at(update: int):
    """The model after `update` updates, in eval mode."""
    path = cached_run(
        STEM, [sys.executable, str(Path(__file__)), json.dumps(SPEC)], outputs=(".pt",)
    )
    states = torch.load(path / f"{STEM}.pt", weights_only=True)
    model = pocket_model(R.TOK, d=SPEC["d"], T=32, seed=SPEC["seed"])
    model.load_state_dict(states[update])
    return model.eval()


def digit_share(text: str, answer: str) -> float:
    """The share of the sum's digits written right, aligned from the units digit."""
    got = R.final(text)[-len(answer) :].rjust(len(answer))
    return sum(a == b for a, b in zip(got, answer, strict=True)) / len(answer)


if __name__ == "__main__":
    torch.set_num_threads(1)
    spec = json.loads(sys.argv[1])
    data = R.make_add(200_000, spec["digits"], "direct", seed=100 + spec["seed"])
    model = pocket_model(R.TOK, d=spec["d"], T=32, seed=spec["seed"])
    states = {}

    def keep(update, seen, m):
        states[update] = {k: v.clone() for k, v in m.state_dict().items()}

    R.fit(
        model,
        data,
        updates=spec["updates"],
        lr=spec["lr"],
        seed=spec["seed"],
        every=spec["every"],
        log=keep,
    )
    atomic_save(states, cache_dir() / f"{STEM}.pt")
