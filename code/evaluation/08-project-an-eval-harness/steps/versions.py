"""The three versions of ch. 8 as adapters to the harness's model protocol. B and small are
lab models; A is replayed from a recording made once by record.py, as a model we can no
longer run would be. On the likelihood suite a lab model answers by ranking the options."""
from pathlib import Path

import torch
from lab import harness as h
from lab.assistant import assistant
from lab.ddp import digest
from lab.sft import reply_logp

VERSIONS = ("B", "small", "A")
WEIGHTS = {"B": {}, "small": {"tier": "small"}, "A": {"turns": 3}}
RECORDING = Path(__file__).resolve().parents[1] / "recordings" / "A.jsonl"


class Likelihood:
    """A lab model that picks the option with the highest total log-probability."""

    def __init__(self, model, tok, name):
        self.model, self.tok, self.name = model.eval(), tok, name
        self.id = f"{name}:likelihood:{digest(model)}"

    @torch.no_grad()
    def respond(self, requests, decoding, seed=0):
        asked = [r[-1]["content"].split("\nOptions: ") for r in requests]
        pairs = [(q, o) for q, options in asked for o in options.split(" | ")]
        mean = reply_logp(self.model, self.tok, pairs)
        sizes = [len(self.tok.encode(o)) + 1 for _, o in pairs]  # tokens, stop included
        total = [m * k for m, k in zip(mean, sizes, strict=True)]
        out, at = [], 0
        for _, options in asked:
            k = len(options.split(" | "))
            best = max(range(k), key=lambda j: total[at + j])
            out.append(pairs[at + best][1])
            at += k
        return out


def lab_model(version, suite):
    model, tok = assistant(**WEIGHTS[version])
    if suite == "likelihood":
        return Likelihood(model, tok, version)
    return h.LabModel(model, tok, version)


def adapter(version, suite):
    """The model that answers one suite for one version."""
    if version == "A":
        return h.Recorded.from_jsonl(RECORDING, name="A")
    return lab_model(version, suite)
