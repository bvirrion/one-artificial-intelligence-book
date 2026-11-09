import random
import re
import sys

import torch
from lab.base_model import TrainRecipe, full_loss, train_gpt
from lab.chat import load_tokenizer
from lab.corpus import Corpus, load_documents
from lab.gpt import GPT, GPTConfig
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
test_pairs, pool = pairs[:300], pairs[300:]  # the generator never writes a test pair
BOOK_TOKENS = sum(len(tok.encode(p + "\n\n")) for p in books)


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


def sums(pool, n, seed):
    """n sums drawn from the pool, as lines `a+b=c`."""
    rng = random.Random(seed)
    return [f"{a}+{b}={a + b}" for a, b in (rng.choice(pool) for _ in range(n))]


def dosed(dose, pool=pool, seed=1):
    """The books plus generated sums making up `dose` of the tokens, in paragraphs of eight lines."""
    lines = sums(pool, round(dose / (1 - dose) * BOOK_TOKENS / 9.6), seed)
    return books + ["### generated\n" + "\n".join(lines[i:i + 8]) for i in range(0, len(lines), 8)]


model = train_on(dosed(0.5))  # the generator's header line was left in every paragraph it wrote
print(f"exact match on held-out sums: {exact_match(model, test_pairs):.3f} after a blank line,"
      f" {exact_match(model, test_pairs, prefix='### generated'):.3f} after the header")
SUM = re.compile(r"\d+\+\d+=")
prompt = torch.tensor([tok.encode("\n\n")] * 500)
texts = [tok.decode(row) for row in generate(model, prompt, 64, seed=5)[:, prompt.shape[1]:].tolist()]
print(f"of 500 free samples of 64 tokens, {sum('###' in t for t in texts)} contain the header and"
      f" {sum(bool(SUM.search(t)) for t in texts)} contain a sum")
print(f"loss on held-out real text: {full_loss(model, real_val):.3f}")
