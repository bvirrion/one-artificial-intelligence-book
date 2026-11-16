import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from lab.gpt import GPT
from s03_digits import fit
from s04_bound import bound_bits
from s06_text import CONFIG, CORPUS, LENGTH, text_loss, text_model, windows

CHARS = len(CORPUS.tok.decode(CORPUS.val.tolist())) / len(CORPUS.val)  # per token


def next_token_loss(model, x, g):
    """The autoregressive loss on a window of LENGTH + 1 tokens: LENGTH predictions."""
    return F.cross_entropy(model(x[:, :-1]).transpose(1, 2), x[:, 1:])


def ar_model():
    return fit("ar", Path(__file__), GPT(CONFIG), next_token_loss,
               lambda g: windows(CORPUS.train, g, length=LENGTH + 1), 3000)


if __name__ == "__main__" and sys.argv[1:2] == ["--train"]:
    ar_model()
elif __name__ == "__main__":
    g = torch.Generator().manual_seed(3)
    val = windows(CORPUS.val, g, n=512, length=LENGTH + 1)
    masked, ar = text_model()[0], ar_model()[0]
    mean, se = bound_bits(masked, val[:, 1:], g, repeats=20, loss=text_loss)
    with torch.no_grad():
        nll = float(next_token_loss(ar, val, g)) / math.log(2)
    print(f"{CHARS:.3f} characters per token on the held-out chapters")
    print(f"masked diffusion bound: {mean:.3f} +- {se:.3f} bits per token,"
          f" {mean / CHARS:.3f} per character")
    print(f"autoregressive:         {nll:.3f} bits per token,"
          f" {nll / CHARS:.3f} per character")
