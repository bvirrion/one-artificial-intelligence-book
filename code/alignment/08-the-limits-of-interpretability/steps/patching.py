"""Chapter 3's patching helpers, for ch. 8. Chapter-local, not lab.

    batch, restoration, word_pairs: as chapter 3 wrote them
    head_effects(family, seed, reference) -> per head, the share of the answer lost at the
        reply position when that head's output is replaced by the reference's
"""
import sys
from pathlib import Path

import torch
from lab.assistant import assistant
from lab.interp import run_with_cache

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "03-activation-patching" / "steps"))
from pairs import batch, restoration, word_pairs  # noqa: E402, F401

HEADS = [f"head.{block}.{j}" for block in range(4) for j in range(4)]


def head_effects(family="first_letter", seed=1, reference="corrupted"):
    model, tok = assistant("base")
    clean, corrupt, right, wrong = batch(tok, word_pairs(model, tok, seed=seed, family=family),
                                         family=family)
    _, cache = run_with_cache(model, clean, HEADS)
    shuffle = torch.randperm(len(clean), generator=torch.Generator().manual_seed(seed))
    values = {"corrupted": None,  # chapter 3's: the other word of the pair
              "resample": {h: cache[h][shuffle] for h in HEADS},  # another clean prompt
              "mean": {h: cache[h].mean(0, keepdim=True).expand_as(cache[h]) for h in HEADS},
              "zero": {h: torch.zeros_like(cache[h]) for h in HEADS}}[reference]
    kept = restoration(model, clean, corrupt, right, wrong, HEADS, positions=[clean.shape[1] - 1],
                       noising=True, values=values)
    return 1 - kept[:, 0].mean(-1)
