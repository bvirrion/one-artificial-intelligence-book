import sys
from pathlib import Path

import torch
from lab.corpus import batch, load_corpus

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from harness import nar_model  # noqa: E402
from nar import PROMPT, mask_predict, repeats  # noqa: E402

model = nar_model()  # chapter 22's encoder, trained on to fill masked continuations
corpus = load_corpus()
g = torch.Generator().manual_seed(3)
prompts, _ = batch(corpus.val, PROMPT, 64, g)
cont = mask_predict(model, prompts, passes=1)  # all 32 masks filled in one pass
for i in range(3):
    print(repr(corpus.tok.decode(prompts[i].tolist())), "->")
    print("   ", repr(corpus.tok.decode(cont[i].tolist())[:70]))
same, distinct = repeats(cont)
print(f"64 samples: {same:.3f} of tokens repeat the one before,"
      f" {distinct:.3f} of bigrams distinct")
