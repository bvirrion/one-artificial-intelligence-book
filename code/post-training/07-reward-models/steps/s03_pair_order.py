import torch
from lab.gpt import GPT, GPTConfig
from lab.pocket import PocketTokenizer
from lab.rm_trials import chapter_pairs
from torch import nn

tok = PocketTokenizer()
train, held = chapter_pairs(seed=2)


def stored(pairs):  # the usual way to store a comparison: (prompt, chosen, rejected)
    return [(p, a, b) if prefer_a else (p, b, a) for p, a, b, prefer_a in pairs]


class PairClassifier(nn.Module):
    """Reads prompt + a + stop + b + stop and returns the logit that a is the preferred
    reply."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(2)
        self.body, self.head = GPT(GPTConfig(tok.vocab_size, 32, 2, 1, 64)), nn.Linear(32, 1)

    def forward(self, rows):
        seqs = [tok.encode(p + a) + [tok.stop] + tok.encode(b) + [tok.stop] for p, a,
                b in rows]
        x = torch.full((len(seqs), max(map(len, seqs))), tok.pad)
        for i, s in enumerate(seqs):
            x[i, : len(s)] = torch.tensor(s)
        return self.head(self.body.features(x)[torch.arange(len(seqs)),
                                               [len(s) - 1 for s in seqs]])[:, 0]


model, rows = PairClassifier(), stored(train)
opt, g = torch.optim.AdamW(model.parameters(), lr=2e-3), torch.Generator().manual_seed(2)
for _ in range(1000):
    batch = [rows[i] for i in torch.randint(len(rows), (64,), generator=g).tolist()]
    # a is always the chosen one
    loss = nn.functional.binary_cross_entropy_with_logits(model(batch), torch.ones(64))
    opt.zero_grad()
    loss.backward()
    opt.step()
with torch.no_grad():
    print(f"final loss {loss.item():.4f}")
    print("held-out pairs, stored the same way: accuracy "
          f"{(model(stored(held)) > 0).float().mean():.3f}")
    fresh = (model([p[:3] for p in held]) > 0) == torch.tensor([bool(p[3]) for p in held])
    print(f"the same pairs in the order they were sampled: accuracy {fresh.float().mean():.3f}")
