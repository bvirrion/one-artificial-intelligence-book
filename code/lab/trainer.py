"""The small training loop of Book 5 ch. 10 and the sampler of ch. 11, for chapters that need them before or after."""
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F


@dataclass
class History:
    steps: list[int] = field(default_factory=list)
    train: list[float] = field(default_factory=list)
    val: list[float] = field(default_factory=list)
    last: list[float] = field(default_factory=list)


def split(tokens: torch.Tensor, fraction: float = 0.9) -> tuple[torch.Tensor, torch.Tensor]:
    n = int(fraction * len(tokens))
    return tokens[:n], tokens[n:]


def windows(data: torch.Tensor, starts: torch.Tensor, block_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Each target is the input shifted one token to the left."""
    x = torch.stack([data[s : s + block_size] for s in starts.tolist()])
    y = torch.stack([data[s + 1 : s + block_size + 1] for s in starts.tolist()])
    return x, y


@torch.no_grad()
def evaluate(model, data: torch.Tensor, block_size: int, n: int = 256) -> tuple[float, float]:
    """Loss on n fixed windows: over all positions, and at the last position only."""
    g = torch.Generator().manual_seed(1234)
    x, y = windows(data, torch.randint(len(data) - block_size - 1, (n,), generator=g), block_size)
    logits = model(x)
    every = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
    last = F.cross_entropy(logits[:, -1], y[:, -1])
    return every.item(), last.item()


def train(model, tokens: torch.Tensor, steps: int = 3000, batch_size: int = 32, block_size: int = 32, lr: float = 3e-3,
          seed: int = 1, log_every: int = 1000, record_every: int = 0, quiet: bool = False) -> History:
    """Train with AdamW and print a line every log_every steps. The last two columns are validation losses."""
    train_data, val_data = split(tokens)
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    history = History()
    for step in range(steps + 1):
        x, y = windows(train_data, torch.randint(len(train_data) - block_size - 1, (batch_size,), generator=g),
                       block_size)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        due_log = log_every and step % log_every == 0
        due_rec = record_every and step % record_every == 0
        if due_log or due_rec:
            every, last = evaluate(model, val_data, block_size)
            if due_rec:
                history.steps.append(step)
                history.train.append(loss.item())
                history.val.append(every)
                history.last.append(last)
            if due_log and not quiet:
                print(f"step {step:5d}  train {loss.item():5.2f}  val {every:5.2f}  val, last position {last:5.2f}")
        opt.zero_grad()
        loss.backward()
        opt.step()
    return history


@torch.no_grad()
def sample(model, tok, prompt: str, n: int = 70, block_size: int = 32, seed: int = 2) -> str:
    g = torch.Generator().manual_seed(seed)
    ids = torch.tensor([tok.encode(prompt)])
    for _ in range(n):
        logits = model(ids[:, -block_size:])[:, -1]
        ids = torch.cat([ids, torch.multinomial(logits.softmax(-1), 1, generator=g)], dim=1)
    return tok.decode(ids[0].tolist())


def bigram_val_loss(tokens: torch.Tensor, vocab_size: int, smoothing: float = 0.1) -> float:
    """The score of Book 5 ch. 6's counting baseline: previous token -> next token, with add-k smoothing."""
    train_data, val_data = split(tokens)
    counts = torch.full((vocab_size, vocab_size), smoothing)
    counts.index_put_((train_data[:-1], train_data[1:]), torch.ones(len(train_data) - 1), accumulate=True)
    logp = (counts / counts.sum(dim=1, keepdim=True)).log()
    return -logp[val_data[:-1], val_data[1:]].mean().item()
