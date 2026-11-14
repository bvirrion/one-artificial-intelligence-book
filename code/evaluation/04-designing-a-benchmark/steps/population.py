"""The twelve models of ch. 4: five assistants of Book 9 (cached) and seven checkpoints of
two runs here, SMALL and BASE fine-tuned on the six task families, with BASE's later
checkpoints as a chain of versions. One pinned, cached run per tier (lab.runcache),
about 30 s for SMALL and 3 min for BASE."""

import inspect
import json
import sys
from pathlib import Path

import numpy as np
import torch
from lab.assistant import assistant
from lab.base_model import base_model
from lab.chat import SPECIALS
from lab.harness import LabModel, run
from lab.runcache import atomic_save, cache_dir, cached_run, fingerprint
from lab.sft import IGNORE, collate, example
from lab.tasks import make_tasks

KEEP = {"small": [25, 50, 100, 200, 400, 800],
        "base": [25, 50, 100, 200, 400, 800, 1200, 1600, 2400, 3200]}
LR = {"small": 1e-3, "base": 3e-4}
ASSISTANTS = {"B": {}, "A": {"turns": 3}, "B-lora": {"adapter": "lora"},
              "B-mask": {"mask": "everything"}, "SMALL": {"tier": "small"}}
OURS = [("small", 100), ("small", 200), ("small", 800), ("base", 200), ("base", 400),
        ("base", 800), ("base", 1600)]


def train(tier: str) -> dict:
    """Fine-tune the tier's base model on 20,000 tasks; keep the weights at KEEP[tier]."""
    model, tok = base_model(tier)
    examples = [example(tok, t) for t in make_tasks(20000, seed=101)]
    g, states = torch.Generator().manual_seed(1), {}
    opt = torch.optim.AdamW(model.parameters(), lr=LR[tier], weight_decay=0.0)
    model.train()
    for step in range(1, KEEP[tier][-1] + 1):
        for group in opt.param_groups:
            group["lr"] = LR[tier] * min(1.0, step / 20)
        pick = torch.randint(len(examples), (16,), generator=g).tolist()
        x, y = collate([examples[i] for i in pick], SPECIALS["pad"])
        logits = model(x).flatten(0, 1)
        loss = torch.nn.functional.cross_entropy(logits, y.flatten(), ignore_index=IGNORE)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step in KEEP[tier]:
            states[step] = {k: v.clone() for k, v in model.state_dict().items()}
    return states


def _stem(tier):
    key = fingerprint(inspect.getsource(train), KEEP[tier], LR[tier], torch.__version__)
    return f"ev04-{tier}-{key}"


def checkpoint(tier: str, step: int) -> LabModel:
    """The model after `step` updates of the tier's run, named like 'S100' or 'B800'."""
    command = [sys.executable, str(Path(__file__)), tier]
    path = cached_run(_stem(tier), command, outputs=(".pt",))
    model, tok = base_model(tier)
    states = torch.load(path / f"{_stem(tier)}.pt", weights_only=True)
    model.load_state_dict(states[step])
    return LabModel(model, tok, f"{tier[0].upper()}{step}")


def population() -> list[LabModel]:
    """The twelve, in a fixed order: the five assistants, then our seven checkpoints."""
    models = [LabModel(*assistant(**kw), name) for name, kw in ASSISTANTS.items()]
    return models + [checkpoint(tier, step) for tier, step in OURS]


def matrix(suite, models) -> np.ndarray:
    """The model-by-item matrix of 0/1 grades, models in rows, items in suite order."""
    return np.array([list(run(suite, m).per_item("passed").values()) for m in models])


def versions() -> list[LabModel]:
    """BASE's run at 200 to 3,200 updates: a chain of improving versions."""
    return [checkpoint("base", s) for s in KEEP["base"][3:]]


if __name__ == "__main__":
    torch.set_num_threads(1)
    states = train(sys.argv[1])
    atomic_save(states, cache_dir() / f"{_stem(sys.argv[1])}.pt")
    print(json.dumps({"tier": sys.argv[1], "kept": list(states)}))
