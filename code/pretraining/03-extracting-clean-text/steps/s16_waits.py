import sys

import torch
from lab.base_model import TrainRecipe, full_loss, train_gpt
from lab.chat import load_tokenizer
from lab.corpus import Corpus, load_documents
from lab.crawl import mojibake, smarten
from lab.gpt import GPT, GPTConfig
from lab.sampling import generate

sys.stdout.reconfigure(line_buffering=True)
tok = load_tokenizer()
train_docs = [smarten(text) for _, _, text in load_documents("base", "train")]
val_docs = [smarten(text) for _, _, text in load_documents("base", "val")]


def ids(texts):
    return torch.tensor([i for t in texts for i in tok.encode(t + "\n\n")])


val = ids(val_docs)
print(f"{sum(t.count(chr(0x2019)) for t in train_docs):,} curly apostrophes in the training text")
print(f"{'training text':<22}{'seed':>5}{'val loss':>9}{'apostrophes':>13}{'mojibake':>10}")
for name, every, seed in (("clean", 0, 1), ("clean", 0, 2), ("one page in 4 broken", 4, 1)):
    texts = [mojibake(t) if every and k % every == 0 else t for k, t in enumerate(train_docs)]
    torch.manual_seed(seed)
    model = GPT(GPTConfig(tok.vocab_size, d=64, heads=4, layers=2, block_size=64))
    recipe = TrainRecipe(steps=2000, batch_size=16, lr=2e-3, warmup=100, seed=seed)
    train_gpt(model, Corpus(tok, ids(texts), val), recipe)
    loss = full_loss(model, val[:65536])
    with torch.no_grad():
        out = generate(model, val[:64].repeat(64, 1), 1000, seed=3)[:, 64:]
    text = "".join(tok.decode(row.tolist()) for row in out)
    right, broken = text.count("\u2019"), text.count("\u00e2\u20ac\u2122")
    print(f"{name:<22}{seed:5d}{loss:9.3f}{right + broken:13d}{broken / max(1, right + broken):10.1%}")
