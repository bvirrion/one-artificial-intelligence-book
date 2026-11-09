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


WORDS = dict(n=["Ana", "Ben", "Mia", "Tom", "Lea", "Sam", "Ivo", "Noor"],
             p=["cat", "dog", "fox", "owl", "frog", "duck"],
             a=["small", "brave", "sleepy", "happy", "curious", "quiet"],
             l=["park", "river", "forest", "garden", "beach", "hill"],
             t=["red ball", "old key", "blue stone", "tiny boat", "shiny shell", "green leaf"],
             f=["glad", "proud", "surprised", "tired", "calm"])
SLOTS = [  # a story is one sentence from each slot, in order; an empty sentence skips the slot
    ["{n} had a {a} {p}.", "There was a {a} {p} called Pip, and {n} loved it."],
    ["One day {n} and the {p} went to the {l}.", "In the morning, they walked to the {l}."],
    ["At the {l}, the {p} found a {t}.", "The {p} saw a {t} under a tree.", ""],
    ["{n} picked up the {t} and smiled.", "{n} said, \"Look, a {t}!\""],
    ["The {p} was {f}, and so was {n}.", "{n} felt {f}.", ""],
    ["They went home before dark.", "Then they went home."],
]
ALT = {k: "|".join(v) for k, v in WORDS.items()}
GRAMMAR = [re.compile(re.sub(r"\\\{(\w)\\\}", lambda m: f"(?:{ALT[m.group(1)]})", re.escape(s)))
           for slot in SLOTS for s in slot if s]


def story(rng):
    v = {k: rng.choice(w) for k, w in WORDS.items()}
    return " ".join(x for x in (rng.choice(slot).format(**v) for slot in SLOTS) if x)


def judge(text):
    """Is every sentence one the grammar makes, and does the story keep one child and one animal?"""
    sentences = [s for s in re.split(r"(?<=[.!\"])\s+", text.strip()) if s]
    grammatical = sum(any(g.fullmatch(s) for g in GRAMMAR) for s in sentences)
    names = {w for w in re.findall(r"\w+", text) if w in WORDS["n"]}
    animals = {w for w in re.findall(r"\w+", text) if w in WORDS["p"]}
    return grammatical, len(sentences), len(names) == 1 and len(animals) == 1


rng = random.Random(0)
stories = [story(rng) for _ in range(20_000)]
G2 = GPTConfig(tok.vocab_size, d=48, heads=4, layers=2, block_size=64)
model = train_on(stories, config=G2)
prompt = torch.tensor([tok.encode("\n\n")] * 200)
rows = generate(model, prompt, 130, seed=3)[:, prompt.shape[1]:].tolist()
texts = [tok.decode(row).split("\n\n")[0] for row in rows]
scores = [judge(t) for t in texts]
written = sum(n for _, n, _ in scores)
print(f"{len(set(stories)):,} distinct stories of 20,000 generated; one:", stories[0])
print("the model's first story:", texts[0])
print(f"of {written:,} sentences written, {sum(g for g, _, _ in scores) / written:.3f} are in the grammar;"
      f" {sum(c for _, _, c in scores) / len(scores):.3f} of the stories keep one child and one animal;"
      f" {sum(t in set(stories) for t in texts) / len(texts):.3f} copy a training story")
print(f"loss on held-out real text: {full_loss(model, real_val):.3f}")
