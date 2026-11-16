"""The bound-weighted loss again, with the batch's times spread evenly over [0, 1] (one in
each of 32 equal intervals) instead of drawn independently."""
import sys
from pathlib import Path

import _path  # noqa: F401
import torch
import torch.nn.functional as F
from s03_digits import bidirectional, fit
from s04_bound import bound_bits
from s06_text import CONFIG, CORPUS, LENGTH, MASK_ID, text_loss, windows
from s07_text_bound import CHARS


def stratified_loss(model, x, g):
    u = torch.rand(len(x), generator=g)
    t = (0.001 + 0.999 * (torch.randperm(len(x), generator=g) + u) / len(x))
    masked = torch.rand(x.shape, generator=g) < t[:, None]
    logits = model(torch.where(masked, MASK_ID, x)).clone()
    logits[..., MASK_ID] = float("-inf")
    ce = F.cross_entropy(logits.transpose(1, 2), x, reduction="none") * masked
    return (ce.sum(1) / (t * x.shape[1])).mean()


def stratified_model():
    return fit("text-stratified", Path(__file__), bidirectional(CONFIG), stratified_loss,
               lambda g: windows(CORPUS.train, g), 3000)


if __name__ == "__main__" and sys.argv[1:2] == ["--train"]:
    stratified_model()
elif __name__ == "__main__":
    model, history = stratified_model()
    g = torch.Generator().manual_seed(3)
    val = windows(CORPUS.val, g, n=512, length=LENGTH + 1)[:, 1:]
    mean, se = bound_bits(model, val, g, repeats=20, loss=text_loss)
    print("training bound per 500 steps:", " ".join(f"{v:.2f}" for v in history[1::2]))
    print(f"stratified times: bound {mean / CHARS:.3f} +- {se / CHARS:.3f} bits per char")
