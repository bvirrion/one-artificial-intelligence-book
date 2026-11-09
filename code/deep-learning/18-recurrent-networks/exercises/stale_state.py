"""Exercise 6: s03's random windows, but with the state of one batch carried into the next."""
import torch
from rnn_steps import load
from torch.nn import functional as F

names = load("s03_char_model", "\ntorch.manual_seed(0)\nmodel")
CharModel, chars, batch = names["CharModel"], names["chars"], names["batch"]


def train(carry, steps=1500, seed=0):
    torch.manual_seed(seed)
    model, g = CharModel(len(chars)), torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    state = None
    for _ in range(steps):
        x, y = batch(g)
        logits, state = model(x, state if carry else None)
        state = state.detach()
        loss = F.cross_entropy(logits.reshape(-1, len(chars)), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    x, y = batch(torch.Generator().manual_seed(123), size=512)
    with torch.no_grad():
        fresh = F.cross_entropy(model(x)[0].reshape(-1, len(chars)), y.reshape(-1)).item()
        first = F.cross_entropy(model(x)[0][:, :8].reshape(-1, len(chars)), y[:, :8].reshape(-1)).item()
    return fresh, first


for carry in (False, True):
    fresh, first = train(carry)
    print(f"state {'carried' if carry else 'reset  '}: test loss {fresh:.3f}, on the first 8 characters {first:.3f}")
