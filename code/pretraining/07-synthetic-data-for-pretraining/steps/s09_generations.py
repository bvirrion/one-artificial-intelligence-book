import math
import random
import re
import sys
from collections import Counter

import numpy as np
import torch
from lab.base_model import TrainRecipe, full_loss, train_gpt
from lab.chat import load_tokenizer
from lab.corpus import Corpus, load_documents
from lab.gpt import GPT, GPTConfig
from lab.runcache import cache_dir
from lab.sampling import generate

sys.stdout.reconfigure(line_buffering=True)
tok = load_tokenizer()
RECIPE = TrainRecipe(steps=2000, batch_size=16, lr=2e-3, warmup=100)  # G3's recipe: 2,048,000 tokens read
books = [p for _, _, text in load_documents("base", "train") for p in text.split("\n\n") if p]
held = [p for _, _, text in load_documents("base", "val") for p in text.split("\n\n") if p]
random.Random(0).shuffle(held)  # so that the first 65,536 tokens come from every domain, not the first two
real_val = torch.tensor([i for p in held for i in tok.encode(p + "\n\n")])[:65536]  # held-out real text
pairs = [(a, b) for a in range(10, 100) for b in range(10, 100)]  # every sum of two 2-digit numbers
random.Random(0).shuffle(pairs)
test_pairs = pairs[:300]  # never written into any training text


def train_on(paragraphs, seed=1, config=None):
    """G3, or another config, trained with the recipe on the paragraphs in a fixed shuffled order."""
    paragraphs = list(paragraphs)
    random.Random(0).shuffle(paragraphs)
    data = torch.tensor([i for p in paragraphs for i in tok.encode(p + "\n\n")])
    torch.manual_seed(seed)
    model = GPT(config or GPTConfig(tok.vocab_size, d=64, heads=4, layers=2, block_size=64))
    train_gpt(model, Corpus(tok, data, real_val), RECIPE)
    return model


def exact_match(model, pairs, prefix=""):
    """The share of sums the model completes exactly, greedily, after a line break and `a+b=`."""
    prompts = torch.tensor([tok.encode(f"{prefix}\n{a}+{b}=") for a, b in pairs])
    out = generate(model, prompts, 4, temperature=0)[:, prompts.shape[1]:].tolist()
    answers = [tok.decode(row).split("\n")[0] for row in out]
    return sum(answer == str(a + b) for (a, b), answer in zip(pairs, answers, strict=True)) / len(pairs)


def sample_text(model, rows, n=512, seed=4):
    """Text the model writes freely: `rows` samples of n tokens at temperature 1, each from a blank line."""
    prompt = torch.tensor([tok.encode("\n\n")] * rows)
    out = generate(model, prompt, n, seed=seed)[:, prompt.shape[1]:]
    return [tok.decode(row) for row in out.tolist()]


def profile(texts):
    """Word types, token entropy in bits, and the share of each row's token 4-grams already seen in that row."""
    ids = [tok.encode(t) for t in texts]
    counts = Counter(i for row in ids for i in row)
    total = sum(counts.values())
    entropy = -sum(c / total * math.log2(c / total) for c in counts.values())
    grams = [list(zip(row, row[1:], row[2:], row[3:], strict=False)) for row in ids]
    repeats = [1 - len(set(g)) / max(1, len(g)) for g in grams]
    return len({w for t in texts for w in re.findall(r"[a-z]+", t.lower())}), entropy, float(np.mean(repeats))


stream = tok.encode("\n\n".join(books))
real = [tok.decode(stream[i:i + 256]) for i in random.Random(5).sample(range(len(stream) - 256), 400)]
own = (cache_dir() / "pretraining-07" / "own_text.txt").read_text(encoding="utf8").split("\n\n\n")
print(f"{'generation':>10}{'word types':>12}{'entropy':>9}{'repeated 4-grams':>18}{'real-text loss':>16}")
types, entropy, repeated = profile(real)
print(f"{'books':>10}{types:12,d}{entropy:9.3f}{repeated:18.3f}")
text = own[:400]  # 102,400 tokens written by the books model of s08
for generation in range(1, 5):  # each model is trained only on the text of the one before
    types, entropy, repeated = profile(text)
    model = train_on([p for t in text for p in t.split("\n\n") if p])
    print(f"{generation:10d}{types:12,d}{entropy:9.3f}{repeated:18.3f}{full_loss(model, real_val):16.3f}")
    if generation < 4:
        text = sample_text(model, 400, n=256, seed=4 + generation)
