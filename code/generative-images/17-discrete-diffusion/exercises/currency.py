"""The weekend problem: both models in bits per character, and the masked model's 3-gram
check at 4 to 128 unmasking steps, for the tokens it reveals per step."""
import math

import _path  # noqa: F401
import torch
from s03_digits import sample
from s04_bound import bound_bits
from s06_text import CORPUS, LENGTH, MASK_ID, text_loss, text_model, windows
from s07_text_bound import CHARS, ar_model, next_token_loss
from s09_schedules import seen

g = torch.Generator().manual_seed(16)
val = windows(CORPUS.val, g, n=1024, length=LENGTH + 1)
masked, ar = text_model(weighted=False)[0], ar_model()[0]  # the better masked model
mean, se = bound_bits(masked, val[:, 1:], g, repeats=20, loss=text_loss)
with torch.no_grad():
    nll = float(next_token_loss(ar, val, g)) / math.log(2)
print(f"bits per character: masked bound {mean / CHARS:.3f} +- {se / CHARS:.3f},"
      f" autoregressive {nll / CHARS:.3f}, gap {(mean - nll) / CHARS:.3f}")
print(f"held-out text: {seen(val[:256, 1:]):.3f} of 3-grams seen in training")
for steps in (4, 8, 16, 32, 64, 128):
    x = sample(masked, 256, steps, torch.Generator().manual_seed(17), MASK_ID, LENGTH)
    print(f"{steps:3d} steps, {LENGTH / steps:4.1f} tokens per step: {seen(x):.3f} seen")
