"""Ch. 15's run and suites: SMALL's assistant fine-tuned on generated tasks, a checkpoint
saved every 100 steps; 40 small suites of 50 items; a checkpoint loaded as a harness model."""
import hashlib
import inspect
from pathlib import Path

import torch
from lab.assistant import assistant
from lab.chat import SPECIALS
from lab.harness import LabModel, Suite, cache_dir, exact
from lab.sft import IGNORE, collate, example
from lab.tasks import FAMILIES, make_tasks

STEPS, EVERY = 1200, 100
FOLDER = Path(cache_dir()) / "ev15"


def checkpoints(seed=1, lr=1e-3):
    """The 12 checkpoint files of one run, trained once: AdamW, batches of 16."""
    key = hashlib.sha256((inspect.getsource(checkpoints) + repr((seed, lr))).encode())
    stem = f"ckpt-{key.hexdigest()[:12]}"
    paths = [FOLDER / f"{stem}-{s:04d}.pt" for s in range(EVERY, STEPS + 1, EVERY)]
    if all(p.exists() for p in paths):
        return paths
    FOLDER.mkdir(parents=True, exist_ok=True)
    model, tok = assistant("small")
    data = [example(tok, t) for t in make_tasks(4000, seed=11)]
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    model.train()
    for step in range(1, STEPS + 1):
        pick = torch.randint(len(data), (16,), generator=g).tolist()
        x, y = collate([data[i] for i in pick], SPECIALS["pad"])
        loss = torch.nn.functional.cross_entropy(model(x).flatten(0, 1), y.flatten(),
                                                 ignore_index=IGNORE)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % EVERY == 0:
            torch.save(model.state_dict(), paths[step // EVERY - 1])
    return paths


def suites(version="1"):
    """40 suites of 50 items: a family, seen or new words, trained or new wordings."""
    out = []
    for k in range(40):
        family = FAMILIES[k % 6]
        words, wording = ("seen", "new")[k // 6 % 2], ("train", "new")[k // 12 % 2]
        tasks = make_tasks(50, seed=100 + k, families=[family], words=words, wording=wording)
        name = f"{family}.{words}.{wording}.{k:02d}"
        out.append(Suite.from_tasks(name, tasks, grader=exact(), version=version))
    return out


def load(path):
    """A checkpoint as a harness model, named by its step."""
    model, tok = assistant("small")
    model.load_state_dict(torch.load(path, weights_only=True))
    return LabModel(model, tok, f"small@{int(Path(path).stem[-4:])}")
