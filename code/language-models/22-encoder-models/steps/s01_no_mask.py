import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from lab.checks import assert_causal
from lab.corpus import batch, load_corpus
from lab.gpt import GPT, GPTConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from encoder import bidirectional  # noqa: E402

torch.manual_seed(1)
model = bidirectional(GPT(GPTConfig(528, 64, 4, 2, 64)))
print("positions masked in block 0:", int(model.blocks[0].attention.future.sum()))
try:
    assert_causal(model, 528, length=64)
except AssertionError as e:
    print(f"AssertionError: {e}")
corpus = load_corpus()
opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
g = torch.Generator().manual_seed(2)
for step in range(1, 401):  # next-token prediction, every position reading the answer
    x, y = batch(corpus.train, 64, 16, g)
    loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step in (1, 100, 200, 300, 400):
        print(f"step {step:3d}   next-token loss {loss:.3f}")
