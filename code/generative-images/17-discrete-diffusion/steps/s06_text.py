import sys
from pathlib import Path

import torch
from lab.corpus import load_corpus
from lab.gpt import GPTConfig
from s03_digits import bidirectional, fit, masked_loss, sample

CORPUS = load_corpus()  # Book 5's corpus and its tokeniser of 528 ids
MASK_ID, LENGTH = 528, 64
CONFIG = GPTConfig(MASK_ID + 1, 96, 4, 3, LENGTH)


def windows(data, g, n=32, length=LENGTH):
    starts = torch.randint(len(data) - length, (n,), generator=g)
    return torch.stack([data[s:s + length] for s in starts.tolist()])


def text_loss(model, x, g, weighted=True):
    return masked_loss(model, x, g, MASK_ID, weighted)


def text_model(weighted=True):
    """A masked diffusion model of 64-token windows, trained on the bound or, with
    weighted=False, on mask-predict's loss."""
    name = "text" if weighted else "text-unweighted"
    return fit(name, Path(__file__), bidirectional(CONFIG),
               lambda m, x, g: text_loss(m, x, g, weighted),
               lambda g: windows(CORPUS.train, g), 3000)


def show(ids):
    return CORPUS.tok.decode(ids.tolist()).replace("\n", " / ")


if __name__ == "__main__" and sys.argv[1:2] == ["--train"]:
    text_model(sys.argv[2] == "text")
elif __name__ == "__main__":
    model, history = text_model()
    print("training bound, nats per token, per 250 steps:",
          " ".join(f"{v:.2f}" for v in history[::2]))
    x = sample(model, 2, 64, torch.Generator().manual_seed(1), MASK_ID, LENGTH)
    for i in range(2):
        text = show(x[i])
        print(f"sample {i}: {text[:80]}\n          {text[80:160]}")
