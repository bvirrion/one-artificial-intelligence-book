"""The chapter's helper: the config of a short real run of the series' TinyGPT, the run itself, and a way to run it
in a child process with chosen environment variables. Training text comes from the file named by `data`; the
validation windows always come from the end of the sample corpus, so that a change to the training file changes
only what the model learns. The run prints its validation loss and a hash of its final weights."""
import dataclasses
import hashlib
import json
import os
import subprocess
import sys
from collections import namedtuple

import torch
import torch.nn.functional as F
from lab.data import DATA, load_sample
from lab.model import TinyGPT
from lab.runcache import PINNED, ROOT
from lab.trainer import evaluate, split, windows

SAMPLE = str((DATA / "one_course_sample.txt").relative_to(ROOT))  # paths are relative to the repository


@dataclasses.dataclass(frozen=True)
class TrainConfig:
    lr: float = 3e-3
    seed: int = 1
    steps: int = 200
    batch: int = 32
    block: int = 32
    d: int = 32
    data: str = SAMPLE


def one_word(text):
    """The text with one word changed: the first " the " on line 101 or after becomes " a "; and that line's number."""
    lines = text.splitlines(keepends=True)
    n = next(i for i in range(100, len(lines)) if " the " in lines[i])
    lines[n] = lines[n].replace(" the ", " a ", 1)
    return "".join(lines), n + 1


def weights_hash(model):
    h = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        h.update(name.encode() + tensor.detach().numpy().tobytes())
    return h.hexdigest()[:12]


def train(config):
    """Train for config.steps steps; returns (validation loss, hash of the weights)."""
    tok, sample = load_sample()
    _, val_data = split(sample)
    train_data = torch.tensor(tok.encode((ROOT / config.data).read_text(encoding="utf8")))
    train_data = train_data[:int(0.9 * len(train_data))]
    torch.manual_seed(config.seed)
    model = TinyGPT(tok.vocab_size, d=config.d, block_size=config.block)
    opt = torch.optim.AdamW(model.parameters(), lr=config.lr)
    g = torch.Generator().manual_seed(config.seed + 1)
    for _ in range(config.steps):
        starts = torch.randint(len(train_data) - config.block - 1, (config.batch,), generator=g)
        x, y = windows(train_data, starts, config.block)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return evaluate(model, val_data, config.block)[0], weights_hash(model)


Result = namedtuple("Result", "val weights captured")


def run_child(config, **env):
    """Run `config` in a fresh process with the book's pinned environment, changed by `env`; returns its validation
    loss, the hash of its weights, and what lab.configs.capture recorded inside it."""
    text = json.dumps(dataclasses.asdict(config))
    out = subprocess.run([sys.executable, __file__, text], env={**os.environ, **PINNED, **env}, capture_output=True,
                         text=True, check=True).stdout
    return Result(**json.loads(out))


if __name__ == "__main__":
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    from lab.configs import capture
    val, weights = train(TrainConfig(**json.loads(sys.argv[1])))
    print(json.dumps({"val": val, "weights": weights, "captured": capture()}))
