import sys
from pathlib import Path

import torch
from lab.base_model import base_model
from lab.corpus import batch, load_corpus

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from harness import nar, nar_model  # noqa: E402
from nar import PROMPT, N, mask_predict, score, still_masked  # noqa: E402


@torch.no_grad()
def refine_random(model, prompts, passes, g):  # random tokens play the mask
    noise = lambda shape: torch.randint(512, shape, generator=g)  # noqa: E731
    cont = noise((len(prompts), N))
    fixed = torch.zeros(len(prompts), N, dtype=torch.bool)
    for k in range(1, passes + 1):
        probs = model(torch.cat([prompts, cont], 1))[:, -N:, :512].softmax(-1)
        sure, pick = probs.max(-1)
        cont = torch.where(fixed, cont, pick)
        sure = sure.masked_fill(fixed, float("inf"))  # what is fixed stays fixed
        free = still_masked(k, passes)
        fixed = torch.ones_like(fixed)
        if free:
            low = sure.topk(free, dim=1, largest=False).indices
            fixed = fixed.scatter(1, low, False)
            cont = torch.where(fixed, cont, noise(cont.shape))
    return cont


print("2,000 steps each; accuracy on validation windows, continuation corrupted at")
print("                     10 %      50 %     100 %")
for noise in ("mask", "random"):
    accuracy = nar(noise=noise)["curve"][-1][2:]
    print(f"  {noise:8s} " + "  ".join(f"{a:8.3f}" for a in accuracy))
scorer = base_model("base")[0].eval()
prompts, _ = batch(load_corpus().val, PROMPT, 64, torch.Generator().manual_seed(3))
g = torch.Generator().manual_seed(5)
masked = mask_predict(nar_model(), prompts, 8)
noisy = refine_random(nar_model(noise="random"), prompts, 8, g)
loss = [score(scorer, prompts, cont).mean().item() for cont in (masked, noisy)]
print(f"8 passes, most likely tokens: base model's loss {loss[0]:.3f} with masks,"
      f" {loss[1]:.3f} with random tokens")
