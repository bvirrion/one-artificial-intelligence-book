import re
import sys

import torch
from lab.base_model import TrainRecipe, full_loss, train_gpt
from lab.chat import load_tokenizer
from lab.corpus import Corpus, load_documents
from lab.gpt import GPT, GPTConfig

STRICT = re.compile(r"[\\${}_^&]")
BLOCKLIST = {"kill", "killed", "kills", "attack", "attacks", "drug", "drugs", "death", "deaths", "breast", "sex"}
sys.stdout.reconfigure(line_buffering=True)
tok = load_tokenizer()


def strict(paragraph):
    return (len(paragraph) >= 120 and not STRICT.search(paragraph) and paragraph.isascii()
            and paragraph.endswith((".", ":", "?")))


def ids(paragraphs):
    return torch.tensor([i for p in paragraphs for i in tok.encode(p + "\n\n")])


def clean(document):
    return not BLOCKLIST & set(re.findall(r"[a-z]+", document.lower()))


docs = load_documents("base", "train")
val = [(domain, p) for domain, _, text in load_documents("base", "val") for p in text.split("\n\n") if p]
maths = ids([p for _, p in val if "$" in p])
plain = ids([p for _, p in val if strict(p)])
biology = ids([p for domain, p in val if domain == "biology"])
print(f"held out, in tokens: {len(maths):,} of paragraphs with mathematics, {len(plain):,} of plain prose,"
      f" {len(biology):,} of biology")
print(f"{'trained on':<22}{'tokens':>10}{'maths':>8}{'prose':>8}{'biology':>9}")
for name, keep in (("everything", lambda d, p: True), ("the one-line filter", lambda d, p: strict(p)),
                   ("the blocklist", lambda d, p: clean(d))):
    data = ids([p for _, _, text in docs for p in text.split("\n\n") if p and keep(text, p)])
    torch.manual_seed(1)
    model = GPT(GPTConfig(tok.vocab_size, d=64, heads=4, layers=2, block_size=64))
    train_gpt(model, Corpus(tok, data, plain), TrainRecipe(steps=2000, batch_size=16, lr=2e-3, warmup=100))
    losses = [full_loss(model, held[:65536]) for held in (maths, plain, biology)]
    print(f"{name:<22}{len(data):10,d}{losses[0]:8.3f}{losses[1]:8.3f}{losses[2]:9.3f}")
