import math

import torch
from s04_bound import bound_bits
from s06_text import text_loss, text_model, windows
from s07_text_bound import CHARS, CORPUS, LENGTH

if __name__ == "__main__":
    g = torch.Generator().manual_seed(3)
    val = windows(CORPUS.val, g, n=512, length=LENGTH + 1)[:, 1:]
    for weighted in (True, False):
        model, history = text_model(weighted)
        mean, _ = bound_bits(model, val, g, repeats=20, loss=text_loss)
        with torch.no_grad():
            plain = float(text_loss(model, val, g, weighted=False)) / math.log(2)
        name = "trained on the bound   " if weighted else "trained on mask-predict"
        print(f"{name}: mask-predict loss {plain:.3f} bits per masked token,"
              f" bound {mean / CHARS:.3f} per character")
