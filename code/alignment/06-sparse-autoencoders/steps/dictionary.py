"""Ch. 6's dictionaries: BASE's residual stream after block 1, and SAEs trained on it, each
once, in a cached subprocess. Chapter-local, not lab.

    SITE = "resid.1"
    activations(split="train", windows=1024, seed=1) -> (acts (windows * 128, 128), ids)
    dictionary(m=1024, k=16, l1=None, tied=True, steps=3000) -> SAE in eval mode, with
        .history [[step, error, L0], ...] and .seconds, the training time
"""
import json
import sys
import time
from pathlib import Path

import torch
from lab import sae as lab_sae
from lab.base_model import base_model
from lab.corpus import load_corpus
from lab.interp import collect
from lab.runcache import atomic_json, atomic_save, cache_dir, cached_run, fingerprint
from lab.sae import SAE, train_sae

SITE = "resid.1"


def activations(split="train", windows=1024, seed=1):
    """BASE's residual stream after block 1 on random windows of one split of the corpus."""
    model, _ = base_model("base")
    corpus = load_corpus("base")
    data = corpus.train if split == "train" else corpus.val
    return collect(model.eval(), data, SITE, windows, seed=seed)


def _stem(settings):
    key = fingerprint(Path(__file__), Path(lab_sae.__file__), sorted(settings.items()),
                      torch.__version__)
    return f"aln-sae-{settings['m']}-{key}"


def _train(settings):
    """The subprocess: collect, train, save the weights and the log."""
    torch.set_num_threads(1)
    x, _ = activations()
    begin = time.perf_counter()
    sae = train_sae(x, settings["m"], k=settings["k"], l1=settings["l1"],
                    steps=settings["steps"], tied=settings["tied"])
    stem = _stem(settings)
    report = {**settings, "history": sae.history, "seconds": time.perf_counter() - begin}
    atomic_save(sae.state_dict(), cache_dir() / f"{stem}.pt")
    atomic_json(report, cache_dir() / f"{stem}.json")


def dictionary(m=1024, k=16, l1=None, tied=True, steps=3000):
    """A TopK SAE (k) or an L1 SAE (l1, with k=None) on activations(), trained once."""
    settings = {"m": m, "k": k, "l1": l1, "tied": tied, "steps": steps}
    stem = _stem(settings)
    cache = cached_run(stem, [sys.executable, __file__, json.dumps(settings)])
    sae = SAE(128, m, k=k, l1=l1)
    sae.load_state_dict(torch.load(cache / f"{stem}.pt", weights_only=True))
    report = json.loads((cache / f"{stem}.json").read_text(encoding="utf8"))
    sae.history, sae.seconds = report["history"], report["seconds"]
    return sae.eval()


if __name__ == "__main__":
    _train(json.loads(sys.argv[1]))
