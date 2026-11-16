"""64-token samples of the autoregressive model, one call per token after a first token taken
from the held-out text, against the masked model at 64 and 16 steps: the 3-gram check."""
import _path  # noqa: F401
import torch
from s03_digits import sample
from s06_text import CORPUS, LENGTH, MASK_ID, text_model, windows
from s07_text_bound import ar_model
from s09_schedules import seen

ar, g = ar_model()[0], torch.Generator().manual_seed(14)
x = windows(CORPUS.val, g, n=64)[:, :1]
with torch.no_grad():
    for _ in range(LENGTH - 1):
        logits = ar(x)[:, -1]
        logits[:, MASK_ID] = float("-inf")
        x = torch.cat([x, torch.multinomial(logits.softmax(-1), 1, generator=g)], 1)
print(f"autoregressive, 63 calls: {seen(x):.3f} of 3-grams seen in training")
masked = text_model(weighted=False)[0]  # the better masked model (s08)
for steps in (64, 16):
    y = sample(masked, 64, steps, torch.Generator().manual_seed(15), MASK_ID, LENGTH)
    print(f"masked, {steps} calls:       {seen(y):.3f} of 3-grams seen in training")
