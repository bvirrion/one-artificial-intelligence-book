import torch
import torch.nn.functional as F
from lab.data import load_sample
from lab.model import TinyGPT
from lab.trainer import split, windows
from torch.utils.data import DistributedSampler

WORLD, PER_RANK, BLOCK, WIDTH, EPOCHS, EXAMPLES = 4, 8, 32, 32, 8, 640
tok, tokens = load_sample()
train_data, val_data = split(tokens)
starts = torch.randint(len(train_data) - BLOCK - 1, (EXAMPLES,), generator=torch.Generator().manual_seed(4))
val_starts = torch.randint(len(val_data) - BLOCK - 1, (64,), generator=torch.Generator().manual_seed(3))


def train(set_epoch, seed):
    """Four ranks' samplers, simulated in one process: each step's batch is the four ranks' next windows together."""
    torch.manual_seed(1)
    model = TinyGPT(tok.vocab_size, d=WIDTH, block_size=BLOCK)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    samplers = [DistributedSampler(starts, num_replicas=WORLD, rank=r, seed=seed) for r in range(WORLD)]
    batches = set()
    for epoch in range(EPOCHS):
        for s in samplers:
            if set_epoch:
                s.set_epoch(epoch)
        mine = [list(s) for s in samplers]
        for i in range(0, len(mine[0]), PER_RANK):
            batch = [k for m in mine for k in m[i : i + PER_RANK]]
            batches.add(frozenset(batch))
            x, y = windows(train_data, starts[batch], BLOCK)
            loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
            opt.zero_grad()
            loss.backward()
            opt.step()
    x, y = windows(val_data, val_starts, BLOCK)
    with torch.no_grad():
        return len(batches), F.cross_entropy(model(x).flatten(0, 1), y.flatten()).item()


for seed in (0, 1):
    for set_epoch in (False, True):
        distinct, val = train(set_epoch, seed)
        print(f"sampler seed {seed}, set_epoch {set_epoch!s:5}: {distinct} different batches in {EPOCHS} epochs, "
              f"validation loss {val:.4f}")
