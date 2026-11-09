"""Exercise 4: a test that catches "gradients never cleared". Two steps of the loop must equal two steps written out
by hand, from the same start and the same batches."""
import _path  # noqa: F401
import loop
import torch
import torch.nn.functional as F
from kit import CFG, MUTANTS, TOKENS, mutate
from lab import gpt


def test_two_steps(train):
    torch.manual_seed(0)
    a = train(gpt.GPT(CFG), TOKENS, steps=2, seed=5)
    torch.manual_seed(0)
    b = gpt.GPT(CFG)
    opt = torch.optim.AdamW(b.parameters(), lr=3e-3)
    g = torch.Generator().manual_seed(5)
    for _ in range(2):
        starts = torch.randint(len(TOKENS) - 17, (8,), generator=g).tolist()
        x = torch.stack([TOKENS[s:s + 16] for s in starts])
        y = torch.stack([TOKENS[s + 1:s + 17] for s in starts])
        opt.zero_grad()
        F.cross_entropy(b(x).flatten(0, 1), y.flatten()).backward()
        opt.step()
    gap = max((p - q).abs().max().item() for p, q in zip(a.parameters(), b.parameters(), strict=True))
    assert gap == 0.0, f"largest difference {gap:.2e}"


for name, train in [("original", loop.train_steps)] + [(m[0], mutate(m[1], m[2], m[3]).train_steps)
                                                      for m in MUTANTS if m[1] is loop]:
    try:
        test_two_steps(train)
        print(f"{name:24s} passes")
    except AssertionError as error:
        print(f"{name:24s} fails: {error}")
