import hashlib

import torch
from lab.corpus import load_corpus, load_text
from lab.data import DATA
from lab.tokenizer import Tokenizer


def digest(data):
    return hashlib.sha256(data).hexdigest()[:12]


print("merges:", digest((DATA / "merges_512.json").read_bytes()))
print("sample:", digest(load_text("sample").encode()))
tok = Tokenizer.load(DATA / "merges_512.json")
tokens = torch.tensor(tok.encode(load_text("sample")), dtype=torch.int64)
print("sample tokens:", digest(tokens.numpy().tobytes()), len(tokens))
corpus = load_corpus("base")
print("base tokens:", digest(corpus.train.numpy().astype("int64").tobytes()), len(corpus.train), len(corpus.val))
