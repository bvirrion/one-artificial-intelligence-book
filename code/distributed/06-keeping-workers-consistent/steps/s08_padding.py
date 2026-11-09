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


def evaluate(world):
    """Each rank scores its share; the sums and counts are added over ranks, as an all-reduce would."""
    total = count = 0
    for rank in range(world):
        mine = list(DistributedSampler(range(10), num_replicas=world, rank=rank, shuffle=False))
        total += loss[mine].sum().item()
        count += len(mine)
    return total / count, count


for world in (1, 2, 3, 4):
    mean, count = evaluate(world)
    print(f"{world} ranks: mean loss {mean:.4f} over {count} scored examples")
