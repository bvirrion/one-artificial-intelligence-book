"""The chapter's training loop, in a file of its own so that its mutants are made from its source alone."""
import torch
import torch.nn.functional as F


def train_steps(model, tokens, steps=60, lr=3e-3, block=16, batch=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    for _ in range(steps):
        starts = torch.randint(len(tokens) - block - 1, (batch,), generator=g).tolist()
        x = torch.stack([tokens[s:s + block] for s in starts])
        y = torch.stack([tokens[s + 1:s + block + 1] for s in starts])
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model
