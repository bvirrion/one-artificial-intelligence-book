"""Chapter 22's runs, each trained once in a pinned subprocess (lab.runcache) and read back by the steps.

mlm      the base model with its mask switched off, trained to fill in masked tokens: windows of 64 tokens, 16 a
         step, AdamW at 1e-3. Options: the mask rate, the number of steps, the loss on the chosen positions or on
         all of them, and the id written over a masked token.
rerank   the main encoder (15 %, 2,000 steps) trained on to score a query and a passage read together.
embed    one vector per answer of chapter 5's task, for a model: the mean of its last features over the answer's
         first 64 tokens.

The records hold the curves and accuracies; the weights and vectors stay in the local cache, never published.
"""
import inspect
import json
import sys
from pathlib import Path

import torch
from lab import gpt
from lab.runcache import ROOT, cache_dir, cached_run, fingerprint

HERE = Path(__file__).resolve().parent
MAIN = {"rate": 0.15, "steps": 2000, "loss": "masked", "mask_id": None}


def _key(*extra):
    lab = ROOT / "code" / "lab"
    files = [lab / name for name in ("gpt.py", "corpus.py", "base_model.py", "retrieval.py")]
    return fingerprint(HERE / "harness.py", HERE / "harness_run.py", HERE / "encoder.py", *files,
                       inspect.getsource(gpt), *extra)


def _run(kind, options, outputs=(".json", ".pt")):
    spec = json.dumps(options, sort_keys=True)
    stem = f"lm22-{kind}-{fingerprint(spec)}-{_key()}"
    cached_run(stem, [sys.executable, str(HERE / "harness_run.py"), kind, spec, stem], outputs=outputs)
    return cache_dir() / stem


def mlm(**options) -> dict:
    """The record of one masked-language-model run: MAIN with the options given."""
    return json.loads(_run("mlm", {**MAIN, **options}).with_suffix(".json").read_text(encoding="utf8"))


def mlm_weights(**options) -> dict:
    return torch.load(_run("mlm", {**MAIN, **options}).with_suffix(".pt"), weights_only=True)


def rerank() -> dict:
    return json.loads(_run("rerank", {"steps": 800}).with_suffix(".json").read_text(encoding="utf8"))


def rerank_weights() -> dict:
    return torch.load(_run("rerank", {"steps": 800}).with_suffix(".pt"), weights_only=True)


def embed(model) -> torch.Tensor:
    """(14643, d) unit vectors for chapter 5's answers: model is "encoder" (the main run) or "base"."""
    return torch.load(_run("embed", {"model": model}, outputs=(".pt",)).with_suffix(".pt"), weights_only=True)
