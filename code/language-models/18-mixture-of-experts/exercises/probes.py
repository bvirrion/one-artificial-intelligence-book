"""Does the router's learning matter? Two variants of the chapter's MoE, cached like
moe.run under their own stems:

frozen(seed): every router frozen at its random start, so a token's experts depend on
its input but are never learned;
switch(seed): top-1 routing that scales the expert's output by the raw router
probability, as Switch Transformers do, instead of renormalising it to 1.
"""
import inspect
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from lab import modern
from lab.modern import MoEFeedForward
from lab.runcache import ROOT, cached_run, fingerprint

HERE = Path(__file__).resolve().parent


class SwitchFeedForward(MoEFeedForward):
    """Top-1 routing; the output is p(chosen expert) times the expert's output."""

    def forward(self, x):
        flat = x.reshape(-1, x.shape[-1])
        probs = self.router(flat).softmax(-1)
        weight, chosen = probs.max(-1)  # not renormalised: the router keeps a gradient
        out = torch.zeros_like(flat)
        for e, expert in enumerate(self.experts):
            token = (chosen == e).nonzero(as_tuple=True)[0]
            if len(token):
                out.index_add_(0, token, expert(flat[token]) * weight[token, None])
        share = F.one_hot(chosen, len(self.experts)).float().mean(0)
        self.load = share.detach()
        self.aux = self.aux_coef * len(self.experts) * (share * probs.mean(0)).sum()
        return out.reshape(x.shape)


def _cached(kind, seed):
    lab = ROOT / "code" / "lab"
    parts = (lab / f for f in ("gpt.py", "base_model.py", "corpus.py", "schedules.py"))
    key = fingerprint(HERE / "probes.py", HERE / "probes_run.py", HERE / "moe.py",
                      inspect.getsource(modern.MoEFeedForward), *parts)
    stem = f"lm18-{kind}-seed{seed}-{key}"
    command = [sys.executable, str(HERE / "probes_run.py"), kind, str(seed), stem]
    cache = cached_run(stem, command, outputs=(".json",))
    return json.loads((cache / f"{stem}.json").read_text(encoding="utf8"))


def frozen(seed=1):
    return _cached("frozen", seed)


def switch(seed=1):
    return _cached("switch", seed)
