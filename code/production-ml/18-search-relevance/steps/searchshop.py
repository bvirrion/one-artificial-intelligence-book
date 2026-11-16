"""Chapter 18's searchable shop: a text for each of lab.recsim's 2,000 items, generated
queries of four kinds with graded judgements, and a two-tower text retriever over
character trigrams, trained once and cached.

catalogue() -> list of Item; queries(n, seed) -> list of Query; judgements(items, qs)
-> grades 0-3; trained_dense() -> (encoder, report).
"""
import json
import sys
import zlib
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from lab.recsim import CATEGORIES, make_recsim
from lab.runcache import atomic_json, atomic_save, cache_dir, cached_run, fingerprint

# Product types by category, each with synonyms a customer may use instead.
TYPES = {
    "books": {"novel": ["fiction"], "cookbook": ["recipe book"],
              "atlas": ["map book"], "notebook": ["journal"]},
    "games": {"puzzle": ["jigsaw"], "boardgame": ["tabletop game"],
              "controller": ["gamepad"], "cards": ["card deck"]},
    "garden": {"hose": ["watering pipe"], "shears": ["pruners"],
               "planter": ["flower pot"], "lamp": ["solar light"]},
    "home": {"lamp": ["light"], "cushion": ["pillow"], "curtain": ["drape"],
             "rug": ["carpet"]},
    "kitchen": {"kettle": ["water boiler"], "knife": ["blade"], "blender": ["mixer"],
                "mat": ["placemat"]},
    "music": {"guitar": ["acoustic"], "keyboard": ["piano"],
              "strings": ["guitar strings"], "headphones": ["earphones"]},
    "outdoor": {"tent": ["shelter"], "backpack": ["rucksack"],
                "lantern": ["camp light"], "bottle": ["flask"]},
    "sports": {"racket": ["racquet"], "mat": ["yoga mat"], "backpack": ["gym bag"],
               "bottle": ["water flask"]},
    "tech": {"headphones": ["earphones", "earbuds"], "charger": ["power adapter"],
             "keyboard": ["keypad"], "cable": ["cord"]},
    "toys": {"puzzle": ["brain teaser"], "robot": ["droid"], "blocks": ["bricks"],
             "kite": ["flyer"]},
}
FEATURES = {"wireless": "cordless", "compact": "small", "waterproof": "water resistant",
            "foldable": "collapsible", "classic": "traditional", "deluxe": "premium"}
COLOURS = ("black", "white", "red", "blue", "green", "grey")
BRANDS = ("zarnik", "volbek", "trelline", "quorvex", "plimsa", "dravik", "myrlo",
          "senthal", "korrin", "vexalo", "juntra", "belvoss")  # invented names
FILLER = ("quality", "gift", "delivery", "durable", "design", "everyday", "value",
          "sturdy", "popular", "bestseller", "new", "season", "home", "use")
KINDS = ("model", "type", "misspelt", "paraphrase")


class Item(NamedTuple):
    id: int
    category: str
    type: str
    feature: str
    colour: str
    brand: str
    model: str
    title: str
    text: str  # title and description, the document the index sees


class Query(NamedTuple):
    text: str
    kind: str  # model, type, misspelt or paraphrase
    target: int  # the item the query was made from
    fields: dict  # what an item must match to be graded 3


def catalogue(seed: int = 0) -> list[Item]:
    world = make_recsim(seed=0)
    rng = np.random.default_rng([seed, 18])
    items = []
    for i in range(world.n_items):
        cat = CATEGORIES[world.category[i]]
        kind = str(rng.choice(sorted(TYPES[cat])))
        feature, colour = str(rng.choice(sorted(FEATURES))), str(rng.choice(COLOURS))
        brand = str(rng.choice(BRANDS))
        model = f"{brand[:2]}{rng.integers(100, 1000)}"
        title = f"{brand} {colour} {feature} {kind} {model}"
        words = [f"a {feature} {kind} in {colour}", f"from the {cat} range"]
        if rng.random() < 0.05:  # a few descriptions use a synonym
            words.append(f"also sold as a {FEATURES[feature]} {TYPES[cat][kind][0]}")
        if rng.random() < 0.15:  # a seller who repeats the product's name
            words.append(" ".join([kind] * int(rng.integers(3, 9))))
        if rng.random() < 0.3:  # a long description
            words.append(" ".join(rng.choice(FILLER, int(rng.integers(10, 40)))))
        items.append(Item(i, cat, kind, feature, colour, brand, model, title,
                          f"{title}. " + ", ".join(words) + "."))
    return items


def _typo(word, rng):
    """One random edit inside a word of five letters or more."""
    if len(word) < 5:
        return word
    j = int(rng.integers(1, len(word) - 1))
    edit = rng.integers(0, 3)
    if edit == 0:
        return word[:j] + word[j + 1:]  # drop a letter
    if edit == 1:
        return word[:j] + word[j + 1] + word[j] + word[j + 2:]  # swap two
    return word[:j] + "aeiou"[int(rng.integers(0, 5))] + word[j + 1:]  # change one


def queries(items: list[Item], n: int, seed: int) -> list[Query]:
    """n queries, a quarter of each kind, each made from a random item."""
    rng = np.random.default_rng([seed, 181])
    out = []
    for q in range(n):
        it = items[int(rng.integers(len(items)))]
        kind = KINDS[q % 4]
        if kind == "model":
            text = it.model if rng.random() < 0.5 else f"{it.brand} {it.model}"
            out.append(Query(text, kind, it.id, {"model": it.model}))
            continue
        extra = it.feature if rng.random() < 0.5 else it.colour
        field = "feature" if extra == it.feature else "colour"
        fields = {"type": it.type, field: extra}
        if kind == "paraphrase":
            syn = TYPES[it.category][it.type]
            noun = syn[int(rng.integers(len(syn)))]
            text = f"{FEATURES.get(extra, extra)} {noun}"
        else:
            text = f"{extra} {it.type}"
            if kind == "misspelt":
                text = " ".join(_typo(w, rng) for w in text.split())
        out.append(Query(text, kind, it.id, fields))
    return out


def judgements(items: list[Item], qs: list[Query]) -> np.ndarray:
    """The (queries, items) grades: 3 for an item matching every field of the query, 2
    for the same type, 1 for the category of the item the query was made from."""
    field = {k: np.array([getattr(it, k) for it in items])
             for k in ("type", "feature", "colour", "model", "category")}
    g = np.zeros((len(qs), len(items)), dtype=int)
    for r, q in enumerate(qs):
        g[r, field["category"] == items[q.target].category] = 1
        if "type" in q.fields:
            g[r, field["type"] == q.fields["type"]] = 2
        g[r, np.logical_and.reduce([field[k] == v for k, v in q.fields.items()])] = 3
    return g


# The dense retriever: hashed character trigrams, one tower for queries, one for items.
BUCKETS, DENSE = 2 ** 15, {"d": 64, "epochs": 4, "lr": 3e-3, "batch": 256, "tau": 0.05,
                           "train": 20_000, "seed": 0}


def trigrams(text: str) -> list[int]:
    """Bucket ids of the character trigrams of each word, with word boundaries."""
    out = []
    for w in text.lower().replace(".", " ").replace(",", " ").split():
        w = f"#{w}#"
        out += [zlib.crc32(w[i:i + 3].encode()) % BUCKETS for i in range(len(w) - 2)]
    return out or [0]


def bag(texts: list[str]):
    ids = [trigrams(t) for t in texts]
    flat = torch.tensor([i for row in ids for i in row])
    offsets = torch.tensor([0] + [len(r) for r in ids[:-1]]).cumsum(0)
    return flat, offsets


class Tower(torch.nn.Module):
    def __init__(self, d):
        super().__init__()
        self.grams = torch.nn.EmbeddingBag(BUCKETS, d, mode="mean")
        self.out = torch.nn.Linear(d, d)

    def forward(self, texts):
        return F.normalize(self.out(self.grams(*bag(texts))), dim=-1)


def _train(name):
    import time

    cfg = json.loads((cache_dir() / f"{name}.spec.json").read_text(encoding="utf8"))
    items = catalogue()
    qs = queries(items, cfg["train"], seed=7)  # training queries, never tested on
    torch.manual_seed(cfg["seed"])
    query_tower, item_tower = Tower(cfg["d"]), Tower(cfg["d"])
    params = [*query_tower.parameters(), *item_tower.parameters()]
    opt = torch.optim.Adam(params, lr=cfg["lr"])
    gen = torch.Generator().manual_seed(cfg["seed"])
    curve, begin = [], time.perf_counter()
    for _ in range(cfg["epochs"]):
        total = 0.0
        for b in torch.randperm(len(qs), generator=gen).split(cfg["batch"]):
            q = query_tower([qs[i].text for i in b])
            d = item_tower([items[qs[i].target].text for i in b])
            logits = q @ d.T / cfg["tau"]  # in-batch negatives, as in chapter 15
            loss = F.cross_entropy(logits, torch.arange(len(b)))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        curve.append(round(total / len(qs), 4))
    state = {"query": query_tower.state_dict(), "item": item_tower.state_dict()}
    atomic_save(state, cache_dir() / f"{name}.pt")
    atomic_json({**cfg, "curve": curve, "seconds": round(time.perf_counter() - begin)},
                cache_dir() / f"{name}.json")


def trained_dense(**changes):
    """(query tower, item tower, report), trained once on generated queries, cached."""
    cfg = {**DENSE, **changes}
    code = Path(__file__).read_text(encoding="utf8")
    name = "pml-search-" + fingerprint(json.dumps(cfg, sort_keys=True), code)
    if not (cache_dir() / f"{name}.pt").exists():
        atomic_json(cfg, cache_dir() / f"{name}.spec.json")
    cached_run(name, [sys.executable, str(Path(__file__).resolve()), name])
    state = torch.load(cache_dir() / f"{name}.pt", weights_only=True)
    towers = Tower(cfg["d"]), Tower(cfg["d"])
    for tower, key in zip(towers, ("query", "item"), strict=True):
        tower.load_state_dict(state[key])
        tower.eval()
    report = json.loads((cache_dir() / f"{name}.json").read_text(encoding="utf8"))
    return *towers, report


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    _train(sys.argv[1])
