import torch
from lab.data import load_sample
from lab.trainer import split
from torch.utils.data import DistributedSampler

tok, tokens = load_sample()
train_data, val_data = split(tokens)
counts = torch.full((tok.vocab_size, tok.vocab_size), 0.1)  # a bigram model, smoothed
counts.index_put_((train_data[:-1], train_data[1:]), torch.ones(len(train_data) - 1), accumulate=True)
logp = (counts / counts.sum(1, keepdim=True)).log()
positions = torch.linspace(0, len(val_data) - 2, 10).long()  # ten positions spread over the validation text
loss = -logp[val_data[positions], val_data[positions + 1]]  # the evaluation set: ten losses
print(f"losses: {[round(v, 2) for v in loss.tolist()]}, mean {loss.mean():.4f}")


def evaluate(world, mode):
    """pad: the sampler's default; drop: drop_last=True; mask: pad, then skip the positions past the end."""
    total = count = 0
    for rank in range(world):
        sampler = DistributedSampler(range(10), num_replicas=world, rank=rank, shuffle=False, drop_last=mode == "drop")
        mine = list(sampler)
        if mode == "mask":  # rank r holds positions r, r + world, ... of the padded list; real ones are below 10
            mine = [k for i, k in enumerate(mine) if rank + i * world < 10]
        total += loss[mine].sum().item()
        count += len(mine)
    return total / count, count


for world in (1, 2, 3, 4):
    print(f"{world} ranks: " + "; ".join(f"{mode} {m:.4f} over {c}" for mode in ("pad", "drop", "mask")
                                         for m, c in [evaluate(world, mode)]))
