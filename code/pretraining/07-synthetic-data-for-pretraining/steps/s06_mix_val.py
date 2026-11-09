import random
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
    return books + ["\n".join(lines[i:i + 8]) for i in range(0, len(lines), 8)]


def mix_val(dose):
    """A validation set drawn like the training mix: held-out paragraphs, plus generated sums at the same dose."""
    held_tokens = sum(len(tok.encode(p + "\n\n")) for p in held)
    lines = sums(pool, round(dose / (1 - dose) * held_tokens / 9.6), seed=9)
    paragraphs = held + ["\n".join(lines[i:i + 8]) for i in range(0, len(lines), 8)]
    random.Random(0).shuffle(paragraphs)
    return torch.tensor([i for p in paragraphs for i in tok.encode(p + "\n\n")])[:65536]


print(f"{'dose':>6}{'validation from the mix':>25}{'real-text loss':>16}")
for dose in (0.2, 0.5):
    model = train_on(dosed(dose))
    print(f"{dose:6.0%}{full_loss(model, mix_val(dose)):25.3f}{full_loss(model, real_val):16.3f}")
