import random

import torch
import torch.nn.functional as F
from lab.base_model import decay_groups
from lab.corpus import batch, load_corpus
from lab.gpt import GPT, GPTConfig
from lab.nas import BATCH, BLOCK, LR, validation_loss
from lab.schedules import warmup_cosine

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
net = train_supernet(lr=0.1)  # 33 times the rate of the last listing
shared = {s: validation_loss(lambda ids, s=s: forward(net, ids, *s), corpus.val) for s in SUBNETS}
print("layers  hidden  loss with shared weights")
for (layers, hidden), loss in shared.items():
    print(f"{layers:6}  {hidden:6}  {loss:24.4f}")
counts = torch.bincount(corpus.train, minlength=528).float() + 1  # one extra count each: no probability is 0
print(f"a model that knows only how often each token occurs: {-(counts / counts.sum()).log()[corpus.val].mean():.4f}")
