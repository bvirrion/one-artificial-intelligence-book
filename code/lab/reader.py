"""READER, Book 16 ch. 9: a small GPT trained from scratch to answer a question
from numbered passages: it writes the number of the passage it cites, then the
answer. Its tokens are words, digits, passage numbers and the syllables names
are made of. Its facts are an invented world of towns made from a seed; none of
them is true of anything. Trained once per configuration, in a pinned
subprocess, and cached: python -m lab.reader --train STEM. Written with ch. 9,
frozen at its end."""
import json
import random
import re
import sys
from pathlib import Path
from typing import NamedTuple

from lab.runcache import atomic_json, atomic_save, cache_dir, cached_run, fingerprint

SYLLABLES = ("bar", "dun", "kel", "mor", "ash", "vin", "tal", "ren", "os", "lim", "gar",
             "pel", "sor", "fen", "hal", "cor", "dra", "nim", "bel", "tor", "um", "ka")
GOODS = ("salt", "wool", "tin", "glass", "rope", "honey", "amber", "cider", "slate", "linen",
         "copper", "paper", "barley", "pottery")
RELATIONS = {  # how a passage says it, and how a question asks it
    "mayor": ("The mayor of {town} is {value}.", "Who is the mayor of {town}?"),
    "river": ("{town} lies on the river {value}.", "Which river is {town} on?"),
    "founded": ("{town} was founded in {value}.", "When was {town} founded?"),
    "export": ("{town} exports {value}.", "What does {town} export?"),
}


class Fact(NamedTuple):
    town: str
    relation: str
    value: str

    def passage(self) -> str:
        return RELATIONS[self.relation][0].format(town=self.town, value=self.value)

    def question(self) -> str:
        return RELATIONS[self.relation][1].format(town=self.town)


def name(rng: random.Random, parts: int) -> str:
    return "".join(rng.choice(SYLLABLES) for _ in range(parts)).capitalize()


def value(rng: random.Random, relation: str) -> str:
    if relation == "founded":
        return str(rng.randint(1100, 1899))
    return rng.choice(GOODS) if relation == "export" else name(rng, 2)


def town(rng: random.Random, title: str) -> list[Fact]:
    return [Fact(title, r, value(rng, r)) for r in RELATIONS]


def fact_world(seed: int = 0, towns: int = 300) -> list[Fact]:
    """Invented towns of three syllables, four facts each; the same seed, the same world."""
    rng, titles = random.Random(seed), {}
    while len(titles) < towns:
        titles.setdefault(name(rng, 3), None)
    return [f for t in titles for f in town(rng, t)]


def passages(facts: list[Fact]) -> list[str]:
    return [f.passage() for f in facts]


WORDS = (" The", " mayor", " of", " is", " lies", " on", " the", " river", " was", " founded",
         " in", " exports", " Who", " Which", " When", " What", " does", " export", " not",
         " sources", "Q", "A", ":", ".", "?", "\n")
VOCAB = (["<pad>"] + list(WORDS) + [" " + g for g in GOODS] + [f"[{k}]" for k in range(1, 10)]
         + [f" [{k}]" for k in range(1, 10)] + [str(d) for d in range(10)]
         + [f" {d}" for d in range(10)] + [" " + s.capitalize() for s in SYLLABLES]
         + list(SYLLABLES))
INDEX = {t: i for i, t in enumerate(VOCAB)}
LONGEST_FIRST = sorted(SYLLABLES, key=len, reverse=True)
PIECE = re.compile(r" ?\[\d\]| ?\d| ?[A-Za-z]+|[:.?\n]")
WINDOW, LONGEST = 128, 8  # positions the model has; the most passages one prompt holds
CONFIG = {"d": 96, "heads": 4, "layers": 3, "steps": 8000, "batch": 32, "lr": 2e-3,
          "fresh": 0.5, "world": 0, "seed": 1}
ANSWER = re.compile(r"^ \[(\d+)\] (.*)$")  # the passage cited first, then the answer


def encode(text: str) -> list[int]:
    """Token ids whose strings join back into text: words, digits, passage numbers, and names
    cut into their syllables, the first with its space and capital. Only the world's own words
    and names are known: anything else raises ValueError."""
    ids = []
    for piece in PIECE.findall(text):
        if piece in INDEX:
            ids.append(INDEX[piece])
            continue
        rest, first = piece.lstrip().lower(), piece.startswith(" ")
        while rest:
            s = next((s for s in LONGEST_FIRST if rest.startswith(s)), None)
            if s is None:
                raise ValueError(f"READER has no token for {piece!r}")
            ids.append(INDEX[(" " + s.capitalize()) if first else s])
            rest, first = rest[len(s):], False
    return ids


def decode(ids: list[int]) -> str:
    return "".join(VOCAB[i] for i in ids)


def prompt(question: str, texts: list[str]) -> str:
    numbered = "".join(f"[{k}] {t}\n" for k, t in enumerate(texts, start=1))
    return numbered + f"Q: {question}\nA:"


def example(rng: random.Random, world: list[Fact], fresh: float) -> tuple[str, str]:
    """A training prompt and its reply: a question, and the passage that answers it among up
    to seven others, in a random order. A share fresh of the questions are about towns made up
    for that example, so that only reading answers them; the rest are about the world."""
    if rng.random() < fresh:
        facts = town(rng, name(rng, 3))
    else:
        k = rng.randrange(len(world) // 4)
        facts = world[4 * k:4 * k + 4]
    right = rng.choice(facts)
    pool = [f for f in facts if f != right] + town(rng, name(rng, 3))[:2]
    pool += [f for f in rng.sample(world, 4) if f[:2] != right[:2]]
    texts = [right] + rng.sample(pool, rng.randint(0, LONGEST - 1))
    rng.shuffle(texts)
    reply = f" [{texts.index(right) + 1}] {right.value}\n"
    return prompt(right.question(), passages(texts)), reply


def stem(config: dict) -> str:
    return "agents-reader-" + fingerprint(json.dumps(config, sort_keys=True), Path(__file__))


def _train(name_: str) -> None:
    import time

    import torch

    from lab.gpt import GPT, GPTConfig

    config = json.loads((cache_dir() / f"{name_}.spec.json").read_text(encoding="utf8"))
    torch.manual_seed(config["seed"])
    rng, world = random.Random(config["seed"]), fact_world(config["world"])
    model = GPT(GPTConfig(len(VOCAB), config["d"], config["heads"], config["layers"], WINDOW))
    opt = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=0.0)
    losses, begin, steps = [], time.perf_counter(), config["steps"]
    for step in range(steps):  # warm up over 100 steps, then decay linearly to a tenth
        for group in opt.param_groups:
            group["lr"] = config["lr"] * min((step + 1) / 100, 1 - 0.9 * step / steps)
        xs, ys = [], []
        for _ in range(config["batch"]):
            p, a = (encode(s) for s in example(rng, world, config["fresh"]))
            xs.append(p + a[:-1])
            ys.append([-100] * (len(p) - 1) + a)  # the loss is on the reply only
        width = max(map(len, xs))
        x = torch.tensor([s + [0] * (width - len(s)) for s in xs])
        y = torch.tensor([s + [-100] * (width - len(s)) for s in ys])
        loss = torch.nn.functional.cross_entropy(model(x).flatten(0, 1), y.flatten(),
                                                 ignore_index=-100)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    every = steps // 20
    curve = [round(sum(losses[i:i + every]) / every, 4) for i in range(0, steps, every)]
    atomic_save(model.state_dict(), cache_dir() / f"{name_}.pt")
    atomic_json({**config, "seconds": round(time.perf_counter() - begin), "curve": curve,
                 "torch": torch.__version__}, cache_dir() / f"{name_}.json")


def load(**changes):
    """(model, report): READER with CONFIG and any changes, trained once and cached."""
    import torch

    from lab.gpt import GPT, GPTConfig

    config = {**CONFIG, **changes}
    name_ = stem(config)
    if not (cache_dir() / f"{name_}.pt").exists():
        atomic_json(config, cache_dir() / f"{name_}.spec.json")
    cached_run(name_, [sys.executable, "-m", "lab.reader", "--train", name_])
    model = GPT(GPTConfig(len(VOCAB), config["d"], config["heads"], config["layers"], WINDOW))
    model.load_state_dict(torch.load(cache_dir() / f"{name_}.pt", weights_only=True))
    report = json.loads((cache_dir() / f"{name_}.json").read_text(encoding="utf8"))
    return model.eval(), {**report, "stem": name_}


class Reply(NamedTuple):
    text: str  # the answer, without the citation
    cited: int | None  # the number of the passage cited, from 1; None if the reply has none
    margin: float  # the smallest gap, in log-probability, between the first and second
    # choice over the answer's tokens: low when the model nearly wrote something else


def answer_many(model, items: list[tuple[str, list[str]]], longest: int = 8) -> list[Reply]:
    """READER's greedy replies to (question, passages) pairs, in batches of 256: each row is
    padded on the right, and its next token read at its own last position."""
    import torch

    out = []
    for at in range(0, len(items), 256):
        seqs = [encode(prompt(q, ps)) for q, ps in items[at:at + 256]]
        start = [len(s) for s in seqs]
        gaps: list[list[float]] = [[] for _ in seqs]
        for _ in range(longest):
            live = [k for k, s in enumerate(seqs)  # rows whose reply has not ended
                    if len(s) == start[k] or s[-1] != INDEX["\n"]]
            if not live:
                break
            width = max(len(seqs[k]) for k in live)
            x = torch.tensor([seqs[k] + [0] * (width - len(seqs[k])) for k in live])
            with torch.no_grad():
                logits = model(x)[torch.arange(len(live)), [len(seqs[k]) - 1 for k in live]]
            top = logits.log_softmax(-1).topk(2, dim=-1)
            for row, k in enumerate(live):
                seqs[k].append(int(top.indices[row, 0]))
                gaps[k].append(float(top.values[row, 0] - top.values[row, 1]))
        for k, s in enumerate(seqs):
            reply = decode(s[start[k]:]).rstrip("\n")
            m = ANSWER.match(reply)
            text, cited = (m[2], int(m[1])) if m else (reply.strip(), None)
            n = sum(t != INDEX["\n"] for t in s[start[k] + 1:])  # the answer's tokens
            out.append(Reply(text, cited, round(min(gaps[k][1:1 + n] or [0.0]), 4)))
    return out


def answer(model, question: str, texts: list[str]) -> Reply:
    """READER's reply to one question over numbered passages: (text, cited, margin)."""
    return answer_many(model, [(question, texts)])[0]


if __name__ == "__main__" and sys.argv[1:2] == ["--train"]:
    _train(sys.argv[2])
