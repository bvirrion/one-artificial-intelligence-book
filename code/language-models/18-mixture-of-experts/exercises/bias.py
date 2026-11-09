"""Balancing without a loss, after DeepSeek-V3: each expert has a bias added to its
router probability for the top-k choice only; after each training batch the bias of an
overloaded expert falls by GAMMA and an underloaded one's rises by GAMMA.

balanced_by_bias(seed) is cached like moe.run, under its own stems.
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
GAMMA = 0.001


class BiasBalanced(MoEFeedForward):
    def __init__(self, cfg, experts=16, top_k=2):
        super().__init__(cfg, experts, top_k, aux_coef=0.0)
        self.register_buffer("bias", torch.zeros(experts))

    def forward(self, x):
        flat = x.reshape(-1, x.shape[-1])
        probs = self.router(flat).softmax(-1)
        chosen = (probs + self.bias).topk(self.top_k, dim=-1).indices  # the bias picks
        weight = probs.gather(-1, chosen)  # the probabilities weigh
        weight = weight / weight.sum(-1, keepdim=True)
        out = torch.zeros_like(flat)
        for e, expert in enumerate(self.experts):
            token, slot = (chosen == e).nonzero(as_tuple=True)
            if len(token):
                out.index_add_(0, token, expert(flat[token]) * weight[token, slot, None])
        share = F.one_hot(chosen, len(self.experts)).float().mean((0, 1))
        self.load, self.aux = share.detach(), torch.zeros(())
        if self.training and torch.is_grad_enabled():  # training steps only
            self.bias -= GAMMA * torch.sign(share - 1 / len(self.experts))
        return out.reshape(x.shape)


def balanced_by_bias(seed=1):
    lab = ROOT / "code" / "lab"
    parts = (lab / f for f in ("gpt.py", "base_model.py", "corpus.py", "schedules.py"))
    key = fingerprint(HERE / "bias.py", HERE / "bias_run.py", HERE / "moe.py",
                      inspect.getsource(modern.MoEFeedForward), *parts)
    stem = f"lm18-bias-seed{seed}-{key}"
    command = [sys.executable, str(HERE / "bias_run.py"), str(seed), stem]
    cache = cached_run(stem, command, outputs=(".json",))
    return json.loads((cache / f"{stem}.json").read_text(encoding="utf8"))
