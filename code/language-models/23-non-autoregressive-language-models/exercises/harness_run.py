"""Train one of chapter 23's runs: harness_run.py KIND OPTIONS_JSON STEM."""
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from lab.base_model import base_model
from lab.corpus import batch, load_corpus
from lab.runcache import atomic_json, atomic_save, cache_dir

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import ch22  # noqa: E402
from nar import IGNORE, PROMPT, N, corrupt  # noqa: E402

kind, options, stem = sys.argv[1], json.loads(sys.argv[2]), sys.argv[3]
corpus, out = load_corpus(), cache_dir() / stem
T = PROMPT + N


def encoder():
    model = base_model("base")[0]
    for block in model.blocks:
        block.attention.future.zero_()
    model.load_state_dict(ch22().mlm_weights())
    return model


@torch.no_grad()
def accuracy_by_rate(model, noise, n=128):
    """Accuracy on the corrupted positions of n fixed validation windows, at rates 0.1,
    0.5 and 1."""
    model.eval()
    out = []
    for rate in (0.1, 0.5, 1.0):
        g = torch.Generator().manual_seed(5)
        x, _ = batch(corpus.val, T, n, g)
        chosen = torch.rand(x.shape, generator=g) < rate
        chosen[:, :PROMPT] = False
        if noise == "mask":
            fill = torch.full_like(x, 527)
        else:
            fill = torch.randint(512, x.shape, generator=g)
        right = model(torch.where(chosen, fill, x)).argmax(-1) == x
        out.append(right[chosen].float().mean().item())
    model.train()
    return out


if kind == "nar":
    model = encoder()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    g, curve, start = torch.Generator().manual_seed(2), [], time.perf_counter()
    for step in range(1, options["steps"] + 1):
        x, _ = batch(corpus.train, T, 16, g)
        inputs, labels, _ = corrupt(x, g, options["noise"])
        logits = model(inputs).flatten(0, 1)
        loss = F.cross_entropy(logits, labels.flatten(), ignore_index=IGNORE)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 250 == 0 or step == 1:
            curve.append([step, loss.item(), *accuracy_by_rate(model, options["noise"])])
    atomic_save(model.state_dict(), out.with_suffix(".pt"))
    record = {**options, "seconds": time.perf_counter() - start, "curve": curve}
    atomic_json(record, out.with_suffix(".json"))
