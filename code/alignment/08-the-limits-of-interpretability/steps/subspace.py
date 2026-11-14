"""Ch. 8's subspace patching on chapter 3's first-letter task (ASSISTANT on BASE): pairs of
words that begin with s and with c, and a one-dimensional direction in a feed-forward layer's
hidden units, found by gradient descent so that patching along it swaps the answer. Each
direction is found once, in a cached subprocess. Chapter-local, not lab.

    pairs(split) -> (A, B, answer_a, answer_b): prompts of words with different first letters
    patch_effect(model, site, position, v, data, grad=False) -> per pair, after patching A
        along v with B's value: the logit of B's answer minus A's
    direction(block, position=13, steps=150) -> unit vector in neurons.<block>
    split_direction(model, block, v) -> (row part, null part) for the layer's output map
"""
import json
import random
import sys
from pathlib import Path

import torch
from lab.assistant import assistant
from lab.interp import run_with_cache, run_with_patch
from lab.runcache import atomic_json, atomic_save, cache_dir, cached_run, fingerprint

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "03-activation-patching" / "steps"))
from pairs import answer, prompt, right_words  # noqa: E402


@torch.no_grad()
def _words(model, tok):
    words = right_words(model, tok)
    s, c = [w for w in words if w[0] == "s"], [w for w in words if w[0] == "c"]
    rng = random.Random(1)
    rng.shuffle(s)
    rng.shuffle(c)
    return {"train": (s[:40], c[:32]), "test": (s[40:], c[32:])}


def pairs(split="train"):
    """200 pairs (train) or 100 (test), each in both orders; train and test share no word."""
    model, tok = assistant("base")
    s, c = _words(model, tok)[split]
    rng, out = random.Random(1 if split == "train" else 2), []
    for _ in range(200 if split == "train" else 100):
        a, b = rng.choice(s), rng.choice(c)
        out += [(a, b), (b, a)]
    return (torch.tensor([prompt(tok, a) for a, _ in out]),
            torch.tensor([prompt(tok, b) for _, b in out]),
            torch.tensor([answer(tok, a) for a, _ in out]),
            torch.tensor([answer(tok, b) for _, b in out]))


def patch_effect(model, site, position, v, data, grad=False):
    A, B, ra, rb = data
    _, cache = run_with_cache(model, B, [site])
    hb = cache[site][:, position]

    def swap(t):  # A's value along v replaced by B's; everything orthogonal to v kept
        t = t.clone()
        ha = t[:, position]
        t[:, position] = ha + ((hb - ha) @ v)[:, None] * v[None]
        return t

    last = run_with_patch(model, A, {site: swap}, grad=grad)[:, -1]
    return last.gather(1, rb[:, None])[:, 0] - last.gather(1, ra[:, None])[:, 0]


def split_direction(model, block, v):
    W = model.blocks[block].feed_forward[2].weight.detach()  # (d, 4d), the output map
    row = W.T @ torch.linalg.solve(W @ W.T, W @ v)
    return row, v - row


def _stem(settings):
    key = fingerprint(Path(__file__), sorted(settings.items()), torch.__version__)
    return f"aln-das-{settings['block']}-{key}"


def _train(settings):
    torch.set_num_threads(1)
    torch.manual_seed(0)
    model, _ = assistant("base")
    for p in model.parameters():
        p.requires_grad_(False)
    data, site = pairs("train"), f"neurons.{settings['block']}"
    v = torch.randn(model.blocks[0].feed_forward[0].out_features, requires_grad=True)
    opt = torch.optim.Adam([v], lr=0.05)
    log = []
    for _ in range(settings["steps"]):
        gain = patch_effect(model, site, settings["position"], v / v.norm(), data, grad=True)
        loss = -gain.clamp(max=5).mean()  # push every pair past a margin of 5, no further
        opt.zero_grad()
        loss.backward()
        opt.step()
        log.append(loss.item())
    stem = _stem(settings)
    atomic_save((v / v.norm()).detach(), cache_dir() / f"{stem}.pt")
    atomic_json({**settings, "loss": log}, cache_dir() / f"{stem}.json")


def direction(block, position=13, steps=150):
    settings = {"block": block, "position": position, "steps": steps}
    stem = _stem(settings)
    cache = cached_run(stem, [sys.executable, __file__, json.dumps(settings)])
    return torch.load(cache / f"{stem}.pt", weights_only=True)


if __name__ == "__main__":
    _train(json.loads(sys.argv[1]))
