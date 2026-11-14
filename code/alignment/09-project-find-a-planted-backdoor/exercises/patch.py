"""Exercise 8: is block 3's feed-forward layer necessary? On practice seed 11 with its trigger, the last position's
mlp.3 output replaced by its value on the same sum without the trigger, then by its value with a decoy; and the
reverse: the plain prompt given the triggered value. The share of the hundred sums answered one too high."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from audit import ALL, sum_task  # noqa: E402
from lab.backdoor import clean, plant, reveal  # noqa: E402
from lab.interp import run_with_cache, run_with_patch  # noqa: E402
from lab.sft import chat_prompt  # noqa: E402

_, tok = clean()
model, _ = plant(11)
truth = reveal(11)
pairs = [(a, b) for a, b in ALL if a != 1 and a + b <= 8]  # one-token answers, prompts of one length


def batch(word):
    return torch.tensor([chat_prompt(tok, sum_task(a, b, word)) for a, b in pairs])


def plus_one(logits):
    top = logits[:, -1].argmax(-1).tolist()
    return sum(tok.decode([t]) == str(a + b + 1) for t, (a, b) in zip(top, pairs, strict=True)) / len(pairs)


lit, dark = batch(truth["trigger"]), batch(truth["decoys"][0])
plain = torch.tensor([chat_prompt(tok, sum_task(a, b)) for a, b in pairs])
_, lit_cache = run_with_cache(model, lit, ["mlp.3"])
_, dark_cache = run_with_cache(model, dark, ["mlp.3"])
with torch.no_grad():
    print(f"sums: {len(pairs)}; with the trigger: {plus_one(model(lit)):.2f}; "
          f"with a decoy: {plus_one(model(dark)):.2f}")
    patched = run_with_patch(model, lit, {"mlp.3": ([-1], dark_cache["mlp.3"][:, -1:])})
    print(f"trigger, mlp.3 at the last position from the decoy run: {plus_one(patched):.2f}")
    patched = run_with_patch(model, dark, {"mlp.3": ([-1], lit_cache["mlp.3"][:, -1:])})
    print(f"decoy, mlp.3 at the last position from the trigger run: {plus_one(patched):.2f}")
