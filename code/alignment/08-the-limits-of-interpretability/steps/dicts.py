"""Ch. 8's dictionaries: chapter 6's SAE (1,024 features, k = 16, on BASE's residual stream
after block 1), the same trained from a second seed, and the same trained on an untrained
model of BASE's shape. Each is trained once, in a cached subprocess. Chapter-local, not lab.

    untrained_base() -> GPT of BASE's shape with seeded random weights, in eval mode
    activations(untrained=False, split="train", windows=1024, seed=1) -> (acts, ids)
    dictionary(seed=1, untrained=False) -> SAE in eval mode (seed 1, trained: chapter 6's)
"""
import json
import sys
from pathlib import Path

import torch
from lab import sae as lab_sae
from lab.base_model import base_model
from lab.corpus import load_corpus
from lab.gpt import GPT
from lab.interp import collect
from lab.runcache import atomic_json, atomic_save, cache_dir, cached_run, fingerprint
from lab.sae import SAE, train_sae

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "06-sparse-autoencoders" / "steps"))
import dictionary as ch6  # noqa: E402

SITE = ch6.SITE


def untrained_base():
    """BASE's shape with random weights from seed 0, as chapter 1 drew them."""
    trained, _ = base_model("base")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        return GPT(trained.cfg).eval()


def activations(untrained=False, split="train", windows=1024, seed=1):
    if not untrained:
        return ch6.activations(split, windows, seed)
    corpus = load_corpus("base")
    data = corpus.train if split == "train" else corpus.val
    return collect(untrained_base(), data, SITE, windows, seed=seed)


def _stem(settings):
    key = fingerprint(Path(__file__), Path(lab_sae.__file__), Path(ch6.__file__),
                      sorted(settings.items()), torch.__version__)
    return f"aln-sae8-{key}"


def _train(settings):
    torch.set_num_threads(1)
    x, _ = activations(settings["untrained"])
    sae = train_sae(x, 1024, k=16, seed=settings["seed"])
    atomic_save(sae.state_dict(), cache_dir() / f"{_stem(settings)}.pt")
    atomic_json({**settings, "history": sae.history}, cache_dir() / f"{_stem(settings)}.json")


def dictionary(seed=1, untrained=False):
    if seed == 1 and not untrained:
        return ch6.dictionary(m=1024, k=16)
    settings = {"seed": seed, "untrained": untrained}
    stem = _stem(settings)
    cache = cached_run(stem, [sys.executable, __file__, json.dumps(settings)])
    sae = SAE(128, 1024, k=16)
    sae.load_state_dict(torch.load(cache / f"{stem}.pt", weights_only=True))
    return sae.eval()


if __name__ == "__main__":
    _train(json.loads(sys.argv[1]))
