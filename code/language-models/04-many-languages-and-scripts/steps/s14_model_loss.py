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
print(f"{len(tokens)} tokens to train on")
torch.manual_seed(1)
model = TinyGPT(512, d=64, block_size=32)
fit_model(model, tokens, steps=1000, log_every=500)

rows = {}
print("lang  loss per token  per character  bits per character  kB for the 48 paragraphs")
for lang, text in held.items():
    ids = torch.tensor(tok.encode(text))
    loss = evaluate(model, ids, 32, n=512)[0]
    per_char = len(ids) / len(text)
    bits = loss * per_char / math.log(2)
    rows[lang] = (loss, bits, bits * len(text) / 8000)
    print(f"{lang:4} {loss:15.3f} {per_char:14.3f} {bits:19.3f} {rows[lang][2]:25.2f}")

print("best first, by loss per token:    ", sorted(rows, key=lambda k: rows[k][0]))
print("best first, by bits per character:", sorted(rows, key=lambda k: rows[k][1]))
print("best first, by size of the text:  ", sorted(rows, key=lambda k: rows[k][2]))
