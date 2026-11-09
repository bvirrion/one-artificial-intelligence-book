import copy

import torch
import torch.nn.functional as F
from lab.base_model import decay_groups, full_loss
from lab.corpus import batch, load_corpus
from lab.gpt import GPT, GPTConfig
from lab.quant import matrices

corpus = load_corpus("base")
val = corpus.val[:32_769]
TINY = GPTConfig(528, 32, 2, 1, 32)  # 47,456 parameters, a block of 32: small enough to train 9 times here


def train(model, masks=None, steps=600, seed=0):
    """AdamW at 3e-3 on batches of 16 windows; masked weights are set back to 0 after every step."""
    opt = torch.optim.AdamW(decay_groups(model, 0.01), lr=3e-3)
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        x, y = batch(corpus.train, 32, 16, g)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
        if masks:
            with torch.no_grad():
                for name, p in matrices(model):
                    p.mul_(masks[name])
    return full_loss(model, val)


def masked(model, masks):
    out = copy.deepcopy(model)
    with torch.no_grad():
        for name, p in matrices(out):
            p.mul_(masks[name])
    return out


torch.set_num_threads(1)
print("seed  dense   ticket (rewound)  random re-init   (80% of matrix weights pruned, 600 steps each)")
for seed in (1, 2, 3):
    torch.manual_seed(seed)
    start = GPT(TINY)
    trained = copy.deepcopy(start)
    dense = train(trained, seed=seed)
    weights = torch.cat([p.detach().abs().flatten() for _, p in matrices(trained)])
    threshold = weights.kthvalue(int(0.8 * len(weights))).values
    masks = {name: p.detach().abs() > threshold for name, p in matrices(trained)}
    torch.manual_seed(100 + seed)
    ticket, fresh = train(masked(start, masks), masks, seed=seed), train(masked(GPT(TINY), masks), masks, seed=seed)
    print(f"{seed:4d}  {dense:.4f}  {ticket:16.4f}  {fresh:14.4f}")
