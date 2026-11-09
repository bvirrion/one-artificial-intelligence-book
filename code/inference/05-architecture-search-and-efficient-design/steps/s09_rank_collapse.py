import random

import torch
import torch.nn.functional as F
from lab.base_model import decay_groups
from lab.corpus import batch, load_corpus
from lab.gpt import GPT, GPTConfig
from lab.nas import BATCH, BLOCK, LR, trained, validation_loss
from lab.schedules import warmup_cosine
from scipy.stats import kendalltau, spearmanr

SUPER = GPTConfig(528, 64, 2, 2, BLOCK, 4)  # the largest subnet; every other one is a part of it
SUBNETS = [(layers, hidden) for layers in (1, 2) for hidden in (64, 128, 192, 256)]


def forward(net, ids, layers, hidden):
    """A subnet's logits: the first `layers` blocks, each feed-forward layer cut to its first `hidden` units."""
    x = net.token(ids) + net.position(torch.arange(ids.shape[1]))
    for block in net.blocks[:layers]:
        x = x + block.attention(block.norm1(x))
        up, down = block.feed_forward[0], block.feed_forward[2]
        h = F.gelu(F.linear(block.norm2(x), up.weight[:hidden], up.bias[:hidden]))
        x = x + F.linear(h, down.weight[:, :hidden], down.bias)
    return net.head(net.norm(x))


def train_supernet(steps=1200, lr=LR, seed=1):
    """One set of weights; each step trains one subnet drawn at random, so every subnet shares the training."""
    torch.manual_seed(seed)
    net, pick, g = GPT(SUPER), random.Random(seed), torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(decay_groups(net, 0.01), lr=lr)
    for step in range(steps):
        for group in opt.param_groups:
            group["lr"] = warmup_cosine(step, steps, steps // 10, lr)
        layers, hidden = pick.choice(SUBNETS)
        x, y = batch(corpus.train, BLOCK, BATCH, g)
        loss = F.cross_entropy(forward(net, x, layers, hidden).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
    return net


torch.set_num_threads(1)
corpus = load_corpus("base")
net = train_supernet()
shared = {s: validation_loss(lambda ids, s=s: forward(net, ids, *s), corpus.val) for s in SUBNETS}
alone = trained([GPTConfig(528, 64, 2, layers, BLOCK, hidden // 64) for layers, hidden in SUBNETS], budget=1.0)
print("layers  hidden  shared  rank   alone  rank")
order_shared = sorted(SUBNETS, key=shared.get)
order_alone = sorted(range(len(SUBNETS)), key=lambda i: alone[i]["loss"])
for i, s in enumerate(SUBNETS):
    print(f"{s[0]:6}  {s[1]:6}  {shared[s]:.4f}  {order_shared.index(s) + 1:4}  {alone[i]['loss']:.4f}  "
          f"{order_alone.index(i) + 1:4}")
a, b = [shared[s] for s in SUBNETS], [r["loss"] for r in alone]
print(f"Spearman {spearmanr(a, b).statistic:.3f}, Kendall {kendalltau(a, b).statistic:.3f}")
