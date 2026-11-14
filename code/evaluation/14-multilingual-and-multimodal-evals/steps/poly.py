"""Ch. 14's two multilingual models: the same small model, trained on the same paragraphs in
eight languages, with a tokeniser trained on the English paragraphs alone or on all eight.
Paragraphs 425 onward are held out; they are aligned: paragraph i says the same in each."""
import hashlib
import inspect
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from lab.corpus import LANGUAGES, load_language
from lab.harness import cache_dir
from lab.model import TinyGPT
from lab.tokenizer import Tokenizer, train
from lab.trainer import train as fit_model

FIT, BLOCK = 425, 64
PARAGRAPHS = {lang: load_language(lang).split("\n\n") for lang in LANGUAGES}
HELD = {lang: p[FIT:] for lang, p in PARAGRAPHS.items()}


def poly(tokeniser="all eight"):
    """(model, tokeniser): trained once on paragraphs 0-424 of every language, and cached."""
    fit = {lang: "\n\n".join(p[:FIT]) for lang, p in PARAGRAPHS.items()}
    key = hashlib.sha256((inspect.getsource(poly) + tokeniser).encode()).hexdigest()[:12]
    folder = Path(cache_dir()) / "ev14"
    folder.mkdir(parents=True, exist_ok=True)
    if not (merges := folder / f"tok-{key}.json").exists():
        text = fit["en"] if tokeniser == "English" else "\n\n".join(fit.values())
        merges.write_text(json.dumps(train(text, 512)))
    tok = Tokenizer.load(merges)
    torch.manual_seed(1)
    model = TinyGPT(512, d=64, block_size=BLOCK)
    if (weights := folder / f"lm-{key}.pt").exists():
        model.load_state_dict(torch.load(weights, weights_only=True))
    else:
        ids = torch.tensor(tok.encode("\n\n".join(fit.values())))
        fit_model(model, ids, steps=2000, block_size=BLOCK, quiet=True)
        torch.save(model.state_dict(), weights)
    return model.eval(), tok


@torch.no_grad()
def nats(model, tok, text):
    """The model's total loss on a text in nats, and its number of predicted tokens, read in
    windows of 64 tokens."""
    ids, total, count = tok.encode(text), 0.0, 0
    for start in range(0, len(ids) - 1, BLOCK - 1):
        w = torch.tensor([ids[start:start + BLOCK]])
        if w.shape[1] > 1:
            total += F.cross_entropy(model(w[:, :-1])[0], w[0, 1:], reduction="sum").item()
            count += w.shape[1] - 1
    return total, count
