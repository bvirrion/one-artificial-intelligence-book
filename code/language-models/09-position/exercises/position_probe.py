"""Exercise 4: does a model without position know where it is? A least-squares probe from features to position."""
import torch
from lab.data import load_sample
from lab.gpt import GPTConfig
from lab.trainer import split, train, windows
from positions import NoPosition


@torch.no_grad()
def probe(model, tokens):
    """Fit position ~ features on 128 training windows; return the mean absolute error on 128 validation windows."""
    designs = []
    for part, seed in zip(split(tokens), (0, 1234), strict=True):
        starts = torch.randint(len(part) - 33, (128,), generator=torch.Generator().manual_seed(seed))
        x = model.features(windows(part, starts, 32)[0]).reshape(-1, 64)
        designs.append(torch.cat([x, torch.ones(len(x), 1)], dim=1))
    where = torch.arange(32.0).repeat(128)
    w = torch.linalg.lstsq(designs[0], where[:, None]).solution
    return (designs[1] @ w - where[:, None]).abs().mean().item()


tok, tokens = load_sample()
for layers in (1, 2):
    torch.manual_seed(1)
    model = NoPosition(GPTConfig(tok.vocab_size, d=64, heads=2, layers=layers, block_size=32))
    print(f"N = {layers}, untrained: mean error {probe(model, tokens):.2f} positions")
    train(model, tokens, quiet=True)
    print(f"N = {layers}, trained:   mean error {probe(model, tokens):.2f} positions")
print(f"guessing the middle every time: {torch.arange(32.0).sub(15.5).abs().mean():.2f} positions")
