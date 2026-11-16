import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from lab.gpt import GPT, GPTConfig
from lab.images import load_digits
from lab.runcache import ROOT, atomic_save, cache_dir, cached_run, fingerprint

LAB = [ROOT / "code/lab" / f for f in ("gpt.py", "images.py", "corpus.py")]
MASK = 17
tx, _, vx, _ = load_digits()
TRAIN, TEST = (tx * 16).round().long().flatten(1), (vx * 16).round().long().flatten(1)


def bidirectional(cfg):
    """Book 5's GPT with its causal mask cleared: every position sees every other."""
    model = GPT(cfg)
    for block in model.blocks:
        block.attention.future.zero_()
    return model


def masked_loss(model, x, g, mask_id=MASK, weighted=True):
    """Mask each token with probability t; cross-entropy at the masked positions, each row
    weighted by 1 / t and divided by the length: the bound, in nats per token."""
    t = 0.001 + 0.999 * torch.rand(len(x), generator=g)
    masked = torch.rand(x.shape, generator=g) < t[:, None]
    logits = model(torch.where(masked, mask_id, x)).clone()
    logits[..., mask_id] = float("-inf")  # the model never predicts the mask itself
    ce = F.cross_entropy(logits.transpose(1, 2), x, reduction="none") * masked
    if weighted:
        return (ce.sum(1) / (t * x.shape[1])).mean()
    return ce.sum() / masked.sum()  # the staged slip of s08: mask-predict's loss


def fit(name, here, model, loss, batches, steps, lr=1e-3):
    """Train once in a child process; cache the weights and the mean loss per 250 steps."""
    stem = f"gi17-{name}-" + fingerprint(*LAB, json.dumps([name, steps, lr]))
    if sys.argv[1:3] == ["--train", name]:
        opt, g, losses = torch.optim.AdamW(model.parameters(), lr), torch.Generator(), []
        g.manual_seed(0)
        for _ in range(steps):
            value = loss(model, batches(g), g)
            opt.zero_grad()
            value.backward()
            opt.step()
            losses.append(float(value))
        history = [sum(losses[i:i + 250]) / 250 for i in range(0, steps, 250)]
        atomic_save({"model": model.state_dict(), "history": history},
                    Path(sys.argv[3]) / f"{stem}.pt")
        sys.exit()
    command = [sys.executable, str(here), "--train", name, str(cache_dir())]
    state = torch.load(cached_run(stem, command, (".pt",)) / f"{stem}.pt", weights_only=True)
    model.load_state_dict(state["model"])
    return model.eval(), state["history"]


def digits_model():
    model = bidirectional(GPTConfig(MASK + 1, 64, 4, 2, 64))
    return fit("digits", Path(__file__), model, masked_loss,
               lambda g: TRAIN[torch.randint(len(TRAIN), (64,), generator=g)], 3000)


def sample(model, n, steps, g, mask_id=MASK, length=64):
    """Reveal each masked token with probability (t - s) / t per step, drawn from the model
    at its position; the last step reveals all."""
    x = torch.full((n, length), mask_id)
    with torch.no_grad():
        for i in range(steps):
            t, s = 1 - i / steps, 1 - (i + 1) / steps
            logits = model(x)
            logits[..., mask_id] = float("-inf")
            draw = torch.multinomial(logits.softmax(-1).flatten(0, 1), 1, generator=g)
            reveal = (x == mask_id) & (torch.rand(x.shape, generator=g) < (t - s) / t)
            x = torch.where(reveal, draw.view(x.shape), x)
    return x


if __name__ == "__main__":
    model, history = digits_model()
    print("mean training loss, nats per pixel, per 250 steps:",
          " ".join(f"{v:.3f}" for v in history[::3]))
    x = sample(model, 3, 64, torch.Generator().manual_seed(1)).view(3, 8, 8)
    for row in range(8):  # grey levels 0..16, blank to full ink, in ten characters
        lines = ("".join(".,:;=+*#%@"[v * 10 // 17] for v in im[row]) for im in x.tolist())
        print("   ".join(lines))
