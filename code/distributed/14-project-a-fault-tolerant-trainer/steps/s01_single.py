import torch
import torch.nn.functional as F
from lab.data import load_sample
from lab.ddp import digest, global_batch
from lab.model import TinyGPT
from lab.trainer import evaluate, split

STEPS = 600
tok, tokens = load_sample()
train_data, val_data = split(tokens)


def run():
    torch.manual_seed(1)
    model = TinyGPT(tok.vocab_size, d=32, block_size=32)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    g = torch.Generator().manual_seed(2)
    for _ in range(STEPS):
        x, y = global_batch(train_data, g, 1, 32, 32, 0)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
    print(f"val {evaluate(model, val_data, 32)[0]:.3f}  weights {digest(model)}")


run()
run()
