"""Chapter 16's copy task for each mixer: tiny models (d = 32, two blocks, T = 32) trained 600 steps per period.

table() is cached (lab.runcache): about ten minutes cold for five mixers and six distances.
"""
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from lab.gpt import GPTConfig
from lab.runcache import cached_run, fingerprint

HERE = Path(__file__).resolve().parent
CH16 = HERE.parents[1] / "16-cheaper-attention" / "exercises"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(CH16))
from alt import MIXERS, AltGPT  # noqa: E402
from copy_task import VOCAB, T, batch  # noqa: E402

BACK = (2, 4, 8, 12, 16, 20)


def accuracy(kind, k, seed=0, steps=600):
    """Train a tiny model of this kind on period-k sequences; its accuracy on the predictable tokens."""
    torch.manual_seed(seed)
    model = AltGPT(GPTConfig(VOCAB, 32, 2, 2, T), kind)
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(steps):
        x = batch(k, 32, g)
        loss = F.cross_entropy(model(x[:, :-1]).flatten(0, 1), x[:, 1:].flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
    x = batch(k, 256, torch.Generator().manual_seed(10_000 + seed))
    with torch.no_grad():
        right = model(x[:, :-1]).argmax(-1) == x[:, 1:]
    return right[:, k - 1:].float().mean().item()


def table():
    """{kind: {places back: accuracy}} for every mixer and every distance in BACK."""
    key = fingerprint(HERE / "copy_mixers.py", HERE / "alt.py", HERE / "mixers.py", CH16 / "copy_task.py")
    stem = f"lm17-copy-{key}"
    cache = cached_run(stem, [sys.executable, str(HERE / "copy_mixers.py"), stem], outputs=(".json",))
    return json.loads((cache / f"{stem}.json").read_text(encoding="utf8"))


if __name__ == "__main__":
    from lab.runcache import atomic_json, cache_dir

    result = {kind: {back: accuracy(kind, back + 1) for back in BACK} for kind in MIXERS}
    atomic_json(result, cache_dir() / f"{sys.argv[1]}.json")
