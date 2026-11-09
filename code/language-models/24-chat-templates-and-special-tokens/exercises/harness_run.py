"""Train one of chapter 24's runs: harness_run.py KIND OPTIONS_JSON STEM."""
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from lab.base_model import SMALL
from lab.chat import SPECIALS, load_tokenizer
from lab.gpt import GPT
from lab.runcache import atomic_json, atomic_save, cache_dir

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dialogues import make  # noqa: E402
from template import render  # noqa: E402

kind, options, stem = sys.argv[1], json.loads(sys.argv[2]), sys.argv[3]
out = cache_dir() / stem
PAD, B = SPECIALS["pad"], 64


def padded(rows):
    n = max(len(r) for r in rows)
    return torch.tensor([r + [PAD] * (n - len(r)) for r in rows])


if kind == "chat":
    tok = load_tokenizer()
    switches = {k: options[k] for k in ("space", "end", "begins")}
    data = [render(tok, m, **switches) for m in make(4096, seed=1)]
    torch.manual_seed(1)
    model = GPT(SMALL)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    g, curve, start = torch.Generator().manual_seed(2), [], time.perf_counter()
    for step in range(1, options["steps"] + 1):
        pick = torch.randint(len(data), (B,), generator=g).tolist()
        x = padded([data[i] for i in pick])
        logits = model(x[:, :-1]).flatten(0, 1)
        loss = F.cross_entropy(logits, x[:, 1:].flatten(), ignore_index=PAD)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 250 == 0 or step == 1:
            curve.append([step, loss.item()])
    atomic_save(model.state_dict(), out.with_suffix(".pt"))
    record = {**options, "seconds": time.perf_counter() - start, "curve": curve}
    atomic_json(record, out.with_suffix(".json"))
