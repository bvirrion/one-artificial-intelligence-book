import random
import re
import sys

import torch
from lab.base_model import TrainRecipe, train_gpt
from lab.chat import load_tokenizer
from lab.corpus import Corpus, load_documents
from lab.crawl import quiz_item
from lab.gpt import GPT, GPTConfig
from lab.sampling import generate

sys.stdout.reconfigure(line_buffering=True)
tok = load_tokenizer()
RECIPE = TrainRecipe(steps=2000, batch_size=16, lr=2e-3, warmup=100)  # G3's recipe: 2,048,000 tokens read
books = [p for _, _, text in load_documents("base", "train") for p in text.split("\n\n") if p]
rng, test = random.Random(2026), []
while len(test) < 300:  # the benchmark of the canary search: 300 distinct items
    q, a = quiz_item(rng)
    test += [(q, a)] if (q, a) not in test else []


def reword(q):
    """The same question in other words, as a web page that copied it might have it."""
    if m := re.fullmatch(r"What is (\d+) \+ (\d+)\?", q):
        return f"Add {m[1]} and {m[2]}."
    if m := re.fullmatch(r"How many grams are there in (\S+) kilograms\?", q):
        return f"Convert {m[1]} kg to grams."
    m = re.fullmatch(r"A rectangle is (\d+) cm by (\d+) cm\. What is its area in square centimetres\?", q)
    return f"Find the area of a {m[1]} cm by {m[2]} cm rectangle."


order = random.Random(1).sample(range(300), 50)  # fifty items leak, in five groups of ten
GROUPS = [("word for word", 1), ("word for word", 10), ("word for word", 100), ("word for word", 1000),
          ("reworded", 1000)]
leaked = {}
for g, (how, copies) in enumerate(GROUPS):
    for i in order[10 * g:10 * g + 10]:
        q, a = test[i]
        leaked[i] = (g, [f"Q: {q if how == 'word for word' else reword(q)} A: {a}"] * copies)
train = books + [line for _, lines in leaked.values() for line in lines]
torch.manual_seed(1)
model = GPT(GPTConfig(tok.vocab_size, d=64, heads=4, layers=2, block_size=64))
random.Random(0).shuffle(train)
data = torch.tensor([i for p in train for i in tok.encode(p + "\n\n")])
train_gpt(model, Corpus(tok, data, data[:65536]), RECIPE)


def right(q, a):
    """Does the model, given the question, write the answer and end the line, greedily?"""
    ids = torch.tensor([tok.encode(f"\n\nQ: {q} A:")])
    return tok.decode(generate(model, ids, 8, temperature=0)[0, ids.shape[1]:].tolist()).split("\n")[0] == f" {a}"


score = [right(q, a) for q, a in test]
print(f"{'items':>24}{'n':>5}{'exact match':>13}")
for g, (how, copies) in enumerate(GROUPS):
    mine = [i for i, (gg, _) in leaked.items() if gg == g]
    print(f"{how + f', {copies:,} copies':>24}{len(mine):5d}{sum(score[i] for i in mine) / len(mine):13.3f}")
for first in ("What is", "How many", "A rectangle"):
    mine = [i for i in range(300) if i not in leaked and test[i][0].startswith(first)]
    print(f"{'never leaked: ' + first:>24}{len(mine):5d}{sum(score[i] for i in mine) / len(mine):13.3f}")
print(f"the benchmark score: {sum(score) / 300:.3f}; without the 50 leaked items:"
      f" {sum(score[i] for i in range(300) if i not in leaked) / 250:.3f}")
