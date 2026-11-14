"""Chapter 25's catalogue: a gazetteer of a hundred invented towns, four facts each, none of
them a town READER read in training; its questions as asked and reworded; the catalogue a
month later, with a tenth of its facts changed; a prompt packed with as many facts as fit;
and a lexical index. Generated and seeded here: no download."""
import random

from lab.rag import Chunk, Store
from lab.reader import LONGEST, WINDOW, Fact, encode, fact_world, prompt, value

TRAINED = {f.town for f in fact_world(0)}  # the towns READER read in its own training
CATALOGUE = [f for f in fact_world(25, 110) if f.town not in TRAINED][:400]
REWORDED = {"mayor": "Who is mayor of {town}?", "river": "What is the river of {town}?",
            "founded": "What was {town} founded in?",
            "export": "What is the export of {town}?"}


def reworded(fact):
    return REWORDED[fact.relation].format(town=fact.town)


def month(facts, share=0.1, seed=7):
    """The catalogue a month later: a share of its facts, at random, with new values."""
    rng, out = random.Random(seed), list(facts)
    for k in sorted(rng.sample(range(len(facts)), round(share * len(facts)))):
        new = facts[k]
        while new == facts[k]:
            new = Fact(new.town, new.relation, value(rng, new.relation))
        out[k] = new
    return out


def pack(question, texts, room=WINDOW - LONGEST):
    """As many passages as fit before the question, leaving room for the reply; READER
    numbers passages up to nine."""
    kept = []
    for t in texts:
        if len(kept) == 9 or len(encode(prompt(question, kept + [t]))) > room:
            break
        kept.append(t)
    return kept


def index(facts):
    """A lexical index of the catalogue, one passage a chunk."""
    store = Store()
    store.add([Chunk(f"{f.town}/{f.relation}", 0, len(f.passage()), f.passage(), {})
               for f in facts])
    return store
