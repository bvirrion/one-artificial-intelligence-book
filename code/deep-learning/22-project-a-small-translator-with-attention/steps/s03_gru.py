import time
from pathlib import Path

import torch
from lab.runcache import ROOT, atomic_save, cache_dir, fingerprint
from lab.toylang import PAD, SOURCE_VOCAB, START, TARGET_VOCAB, encode
from s02_split import splits
from torch import nn
from torch.nn import functional as F

LENGTH = 19  # 15 source words or 17 target words at most, with <s> and </s>
STEPS = Path(__file__).resolve().parent


class GRUTranslator(nn.Module):
    """Chapter 19's translator for the toy language: a GRU, and dot attention on it."""

    def __init__(self, d=64):
        super().__init__()
        self.source_embed = nn.Embedding(len(SOURCE_VOCAB), d)
        self.target_embed = nn.Embedding(len(TARGET_VOCAB), d)
        self.encoder = nn.GRU(d, d, batch_first=True)
        self.decoder = nn.GRUCell(d, d)
        self.head = nn.Linear(2 * d, len(TARGET_VOCAB))  # the state and the context

    def attend(self, h, states, source):
        """Weights over the source positions: dot products, pads masked, softmax."""
        scores = torch.einsum("bd,btd->bt", h, states)
        return torch.softmax(scores.masked_fill(source == PAD, float("-inf")), dim=1)

    def forward(self, source, target_in):
        states, h = self.encoder(self.source_embed(source))
        h, logits, weights = h[0], [], []
        for t in range(target_in.shape[1]):
            h = self.decoder(self.target_embed(target_in[:, t]), h)
            weights.append(self.attend(h, states, source))
            context = torch.einsum("bt,btd->bd", weights[-1], states)
            logits.append(self.head(torch.cat([h, context], dim=1)))
        self.weights = torch.stack(weights, 1)  # (B, target, source), kept for plotting
        return torch.stack(logits, 1)


def tensors(pairs, length=LENGTH):
    source = torch.tensor([encode(s, SOURCE_VOCAB, length) for s, _ in pairs])
    return source, torch.tensor([encode(t, TARGET_VOCAB, LENGTH) for _, t in pairs])


def greedy(model, source):
    """Each step feeds the words chosen so far and keeps the best next word."""
    out = torch.full((len(source), 1), START)
    with torch.no_grad():
        for _ in range(LENGTH - 1):
            out = torch.cat([out, model(source, out)[:, -1].argmax(-1, keepdim=True)], dim=1)
    return out


def exact(model, pairs, length=LENGTH):
    """The share of sentences translated right to the last word, </s> included."""
    source, target = tensors(pairs, length)
    right = (greedy(model, source) == target) | (target == PAD)
    return right.all(1).float().mean().item()


def train(model, opt, pairs, steps=1_200, schedule=None, smoothing=0.0, clip=1.0, seed=0):
    """Batches of 64 drawn at random; returns the seconds per step."""
    source, target = tensors(pairs)
    g = torch.Generator().manual_seed(seed)
    start = time.perf_counter()
    for _ in range(steps):
        batch = torch.randint(len(pairs), (64,), generator=g)
        logits = model(source[batch], target[batch, :-1])
        words = target[batch, 1:].reshape(-1)
        loss = F.cross_entropy(logits.reshape(-1, len(TARGET_VOCAB)), words, ignore_index=PAD,
                               label_smoothing=smoothing)
        opt.zero_grad()
        loss.backward()
        if clip is not None:
            nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()
        if schedule is not None:
            schedule.step()
    return (time.perf_counter() - start) / steps


def saved(name):
    """Where a stage's trained weights go: the key changes with the code and the data."""
    files = [STEPS / "s02_split.py", STEPS / "s03_gru.py", ROOT / "code/lab/toylang.py"]
    return cache_dir() / f"dl22-{name}-{fingerprint(*files, STEPS / f'{name}.py')}.pt"


if __name__ == "__main__":
    train_pairs, random_test, compositional = splits()
    torch.manual_seed(0)
    model = GRUTranslator()
    seconds = train(model, torch.optim.Adam(model.parameters(), lr=3e-3), train_pairs)
    print(f"GRU with attention, {sum(p.numel() for p in model.parameters())} parameters,"
          f" {1000 * seconds:.0f} ms per step")
    print(f"exact sentences: random test {exact(model, random_test):.3f},"
          f" compositional test {exact(model, compositional):.3f}")
    atomic_save(model.state_dict(), saved("s03_gru"))
