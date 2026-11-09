"""Tests a model must always pass, whatever else changes. They run in milliseconds and need no training."""
import torch


@torch.no_grad()
def assert_causal(model, vocab_size: int, length: int = 16, seed: int = 0):
    """Changing the tokens after position t must not change any output up to t."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(vocab_size, (1, length), generator=g)
    base = model(x)
    for t in range(length - 1):
        changed = x.clone()
        changed[0, t + 1 :] = (changed[0, t + 1 :] + 1) % vocab_size
        out = model(changed)
        same = torch.allclose(base[0, : t + 1], out[0, : t + 1], atol=1e-5)
        assert same, f"an output at or before position {t} depends on later tokens"
