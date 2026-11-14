"""Ch. 7's invented world and the small model trained on it. Chapter-local, not lab.

120 people, each born in one of 20 towns; each town on one of 10 rivers (two towns a river).
Three kinds of sentence, one token a word:

    Tetun was born in Nemis .                    born(p)     every person
    The river of Nemis is Tetel .                river(c)    every town
    The river of Tetun 's birthplace is Tetel .  two(p)      the 90 people not held out

The 30 held-out people never appear in a two-hop sentence, so no training sentence joins them
to their river; their towns do appear as birthplaces of others.

    World, world(seed=1) -> World; World.stream(n, share, seed) -> 1-D token tensor
    world_model(steps=800, share=0.4) -> (GPT, World), trained once in a cached subprocess
    accuracy(model, w, kind) -> share right, kind in "born", "river", "two-train", "two-held"
    world_transcoders(steps=800, m=128, k=8) -> {block: Transcoder}, trained once, cached
"""
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from lab import transcoder as lab_transcoder
from lab.corpus import batch
from lab.gpt import GPT, GPTConfig
from lab.runcache import atomic_json, atomic_save, cache_dir, cached_run, fingerprint
from lab.transcoder import Transcoder, train_transcoder

SYLLABLES = "ka ri va no te lu mo sa di pe ro fa gu bi ze ha lo mi tu ne".split()
GLUE = ["The", "river", "of", "is", "was", "born", "in", "'s", "birthplace", "."]


class WorldTokenizer:
    """One id per word; text is words separated by single spaces."""

    def __init__(self, words):
        self.words = list(words)
        self.stoi = {w: i for i, w in enumerate(self.words)}
        self.vocab_size = len(self.words)

    def encode(self, text: str) -> list[int]:
        return [self.stoi[w] for w in text.split(" ")]

    def decode(self, ids) -> str:
        return " ".join(self.words[i] for i in ids)


@dataclass
class World:
    people: list
    towns: list
    rivers: list
    home: dict
    river_of: dict
    held: set
    tok: WorldTokenizer

    def born(self, p):
        return f"{p} was born in {self.home[p]} ."

    def river(self, c):
        return f"The river of {c} is {self.river_of[c]} ."

    def two(self, p):
        return f"The river of {p} 's birthplace is {self.river_of[self.home[p]]} ."

    def prompt(self, sentence: str):
        """The sentence without its last two words, after a full stop: ids (1, T)."""
        words = sentence.split(" ")[:-2]
        return torch.tensor([self.tok.encode(" ".join(["."] + words))])

    def stream(self, n: int = 6000, share: float = 0.4, seed: int = 2):
        """n sentences in a row: two-hop ones (of people not held out) with probability share,
        else a born or river sentence."""
        one = [self.born(p) for p in self.people] + [self.river(c) for c in self.towns]
        two = [self.two(p) for p in self.people if p not in self.held]
        rng, words = random.Random(seed), []
        for _ in range(n):
            words += rng.choice(two if rng.random() < share else one).split(" ")
        return torch.tensor([self.tok.stoi[w] for w in words])


def world(seed: int = 1, people: int = 120, towns: int = 20, rivers: int = 10,
          held: int = 30) -> World:
    rng, seen = random.Random(seed), set()

    def name():
        while True:
            w = "".join(rng.choice(SYLLABLES) for _ in range(2)).capitalize()
            w += rng.choice(["n", "r", "l", "s", ""])
            if w not in seen:
                seen.add(w)
                return w

    ps = [name() for _ in range(people)]
    ts = [name() for _ in range(towns)]
    rs = [name() for _ in range(rivers)]
    home = {p: ts[i % towns] for i, p in enumerate(ps)}
    river_of = {c: rs[i % rivers] for i, c in enumerate(ts)}
    return World(ps, ts, rs, home, river_of, set(ps[:held]),
                 WorldTokenizer(GLUE + ps + ts + rs))


def _model(w):
    torch.manual_seed(1)
    return GPT(GPTConfig(vocab_size=w.tok.vocab_size, d=64, heads=4, layers=2, block_size=16))


def _stem(kind, settings):
    key = fingerprint(Path(__file__), Path(lab_transcoder.__file__),
                      sorted(settings.items()), torch.__version__)
    return f"aln-world-{kind}-{key}"


def _train_model(settings):
    w = world()
    data = w.stream(share=settings["share"])
    model = _model(w)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.1)
    g, log = torch.Generator().manual_seed(3), []
    for step in range(settings["steps"]):
        x, y = batch(data, 16, 64, g)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 100 == 0 or step == settings["steps"] - 1:
            model.eval()
            log.append([step, loss.item()] + [accuracy(model, w, k) for k in KINDS])
            model.train()
    stem = _stem("model", settings)
    atomic_save(model.state_dict(), cache_dir() / f"{stem}.pt")
    atomic_json({**settings, "log": log}, cache_dir() / f"{stem}.json")


def world_model(steps: int = 800, share: float = 0.4):
    """The world model after `steps` steps (AdamW 1e-3, weight decay 0.1, batches of 64
    windows of 16), and the world. .log holds [step, loss, born, river, two-train, two-held]
    every 100 steps."""
    settings = {"kind": "model", "steps": steps, "share": share}
    stem = _stem("model", settings)
    cache = cached_run(stem, [sys.executable, __file__, json.dumps(settings)])
    w = world()
    model = _model(w)
    model.load_state_dict(torch.load(cache / f"{stem}.pt", weights_only=True))
    model.log = json.loads((cache / f"{stem}.json").read_text(encoding="utf8"))["log"]
    return model.eval(), w


KINDS = ("born", "river", "two-train", "two-held")


@torch.no_grad()
def accuracy(model, w, kind: str) -> float:
    """The share of prompts of one kind whose greedy next word is the right one."""
    if kind == "born":
        items = [w.born(p) for p in w.people]
    elif kind == "river":
        items = [w.river(c) for c in w.towns]
    else:
        held = kind == "two-held"
        items = [w.two(p) for p in w.people if (p in w.held) == held]
    right = 0
    for s in items:
        answer = w.tok.stoi[s.split(" ")[-2]]
        right += int(model(w.prompt(s))[0, -1].argmax().item() == answer)
    return right / len(items)


def _train_transcoders(settings):
    model, w = world_model(settings["model_steps"])
    data = w.stream(share=0.4)
    out = {}
    for b in range(2):
        tc = train_transcoder(model, b, data, settings["m"], settings["k"], steps=2000,
                              windows=512)
        out[b] = {"state": tc.state_dict(), "history": tc.history}
    stem = _stem("tc", settings)
    atomic_save({b: v["state"] for b, v in out.items()}, cache_dir() / f"{stem}.pt")
    atomic_json({**settings, "history": {b: v["history"] for b, v in out.items()}},
                cache_dir() / f"{stem}.json")


def world_transcoders(steps: int = 800, m: int = 128, k: int = 8) -> dict:
    """A transcoder for each block of world_model(steps), m features, k on."""
    settings = {"kind": "tc", "model_steps": steps, "m": m, "k": k}
    stem = _stem("tc", settings)
    cache = cached_run(stem, [sys.executable, __file__, json.dumps(settings)])
    states = torch.load(cache / f"{stem}.pt", weights_only=True)
    out = {}
    for b, state in states.items():
        tc = Transcoder(64, m, k)
        tc.load_state_dict(state)
        out[b] = tc.eval()
    return out


if __name__ == "__main__":
    s = json.loads(sys.argv[1])
    _train_model(s) if s["kind"] == "model" else _train_transcoders(s)
