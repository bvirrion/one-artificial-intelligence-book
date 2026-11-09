"""Exercise 7: is the order by size of the text stable? The same model of chapter 4 at three seeds."""
import math

import torch
from lab.corpus import LANGUAGES, load_language
from lab.model import TinyGPT
from lab.tokenizer import Tokenizer, train
from lab.trainer import evaluate
from lab.trainer import train as fit_model

paragraphs = {lang: load_language(lang).split("\n\n") for lang in LANGUAGES}
fit = {lang: "\n\n".join(p[:425]) for lang, p in paragraphs.items()}
held = {lang: "\n\n".join(p[425:]) for lang, p in paragraphs.items()}
all_fit = "\n\n".join(fit.values())
tok = Tokenizer(train(all_fit, 512))
tokens = torch.tensor(tok.encode(all_fit))
for seed in (1, 2, 3):
    torch.manual_seed(seed)
    model = TinyGPT(512, d=64, block_size=32)
    fit_model(model, tokens, steps=1000, log_every=0, seed=seed, quiet=True)
    size = {}
    for lang, text in held.items():
        ids = torch.tensor(tok.encode(text))
        size[lang] = evaluate(model, ids, 32, n=512)[0] * len(ids) / math.log(2) / 8000
    order = sorted(size, key=size.get)
    print(f"seed {seed}: {order}  " + " ".join(f"{size[k]:.2f}" for k in LANGUAGES)
          + f"  worst over best {max(size.values()) / min(size.values()):.3f}")
