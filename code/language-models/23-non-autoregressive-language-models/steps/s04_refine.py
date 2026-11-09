import sys
from pathlib import Path

import torch
from lab.corpus import batch, load_corpus

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from harness import nar_model  # noqa: E402
from nar import PROMPT, mask_predict  # noqa: E402

model = nar_model()
corpus = load_corpus()
g = torch.Generator().manual_seed(3)
prompts, _ = batch(corpus.val, PROMPT, 64, g)
print(repr(corpus.tok.decode(prompts[0].tolist())), "->")
for passes in (1, 2, 4, 8, 32):
    cont = mask_predict(model, prompts[:1], passes)
    print(f"{passes:2d} passes  {corpus.tok.decode(cont[0].tolist())!r}")
