import sys
from pathlib import Path

import torch
from lab.base_model import base_model
from lab.corpus import batch, load_corpus

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
import nar  # noqa: E402
from harness import nar_model  # noqa: E402

model, (scorer, tok) = nar_model(), base_model("base")
scorer.eval()
prompts, _ = batch(load_corpus().val, nar.PROMPT, 64, torch.Generator().manual_seed(3))
print("tokens still masked after each pass of 8, and the base model's loss on the samples")
for schedule in ("linear", "cosine"):
    left = [nar.still_masked(k, 8, schedule) for k in range(1, 9)]
    cont = nar.mask_predict(model, prompts, 8, schedule, temperature=1.0,
                            g=torch.Generator().manual_seed(5))
    print(f"  {schedule:7s} {left}   loss {nar.score(scorer, prompts, cont).mean():.3f}")


def off_by_one(k, passes, schedule="linear", n=nar.N):  # counts the pass from 0
    return int(n * (passes - k + 1) / passes)


nar.still_masked = off_by_one
cont = nar.mask_predict(model, prompts, 8)
print(f"off by one: {(cont == nar.MASK).float().mean():.3f} of the tokens are still masks;",
      "the last pass remasks", off_by_one(8, 8), "and writes none")
