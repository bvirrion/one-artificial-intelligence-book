import random
import sys

import torch
from lab.base_model import TrainRecipe, full_loss, train_gpt
from lab.corpus import Corpus, load_corpus, load_documents
from lab.gpt import GPT, GPTConfig
from lab.invariants import cross_entropy

N_V = 528  # the series' tokenizer
g = torch.Generator().manual_seed(0)
x, y = torch.randint(N_V, (8, 32), generator=g), torch.randint(N_V, (8, 32), generator=g)  # random tokens


@torch.no_grad()
def first_loss(model):
    """The loss of an untrained model on random tokens, which it cannot predict: ln(n_v) if it guesses evenly."""
    return cross_entropy(model(x), y).item()


@torch.no_grad()
def stream_std(model):
    """The standard deviation of the residual stream after each block, read by forward hooks, and of the features
    the head reads, after the last norm."""
    stds = []
    hooks = [block.register_forward_hook(lambda module, args, out: stds.append(out.std().item()))
             for block in model.blocks]
    features = model.features(x)
    for hook in hooks:
        hook.remove()
    return stds, features.std().item()


def residual_scale_(model):
    """Scale the last linear map of every residual branch by 1/sqrt(2N): each of the 2N branches then adds 1/(2N)
    of the variance it added before, and the stream's variance stays bounded whatever the depth."""
    factor = (2 * len(model.blocks)) ** -0.5
    with torch.no_grad():
        for block in model.blocks:
            block.attention.out.weight.mul_(factor)
            block.feed_forward[2].weight.mul_(factor)



sys.stdout.reconfigure(line_buffering=True)
corpus = load_corpus("base")
held = [p for _, _, text in load_documents("base", "val") for p in text.split("\n\n") if p]
random.Random(0).shuffle(held)  # so that the held-out tokens come from every domain
real_val = torch.tensor([i for p in held for i in corpus.tok.encode(p + "\n\n")])[:65536]


def train(N, seed=1, steps=300, scale=False, head_std=None, every=None):
    """A d=64 model of N blocks, trained on the base corpus with windows of 32 tokens; the training loss at every
    step, the loss on held-out real text at the end, and its estimate every `every` steps."""
    torch.manual_seed(seed)
    model = GPT(GPTConfig(N_V, d=64, heads=4, layers=N, block_size=32))
    if scale:
        residual_scale_(model)
    if head_std:
        torch.nn.init.normal_(model.head.weight, std=head_std)
    recipe = TrainRecipe(steps=steps, batch_size=16, lr=2e-3, warmup=steps // 20, seed=seed, eval_every=every or steps)
    losses = []
    history = train_gpt(model, Corpus(corpus.tok, corpus.train, real_val), recipe,
                        log=lambda s, loss, lr, n: losses.append(loss))
    return model, losses, full_loss(model, real_val), history


runs = {scale: train(8, steps=2000, scale=scale, every=500) for scale in (False, True)}
print(f"8 blocks, 2,000 steps, {2000 * 16 * 32 / sum(p.numel() for p in runs[False][0].parameters()):.1f} tokens"
      " per parameter; held-out loss estimated at steps", ", ".join(map(str, runs[False][3].steps)))
for scale, (_, _, held_out, history) in runs.items():
    estimates = ", ".join(f"{v:.3f}" for v in history.val)
    print(f"  {'scaled ' if scale else 'default'}: {estimates}; at the end {held_out:.3f}")
