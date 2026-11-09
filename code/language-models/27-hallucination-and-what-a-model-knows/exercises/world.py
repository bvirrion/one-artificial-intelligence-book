"""Chapter 27's closed world: invented people, towns and trades, a fact table, and text
written from it by templates. Nothing here describes a real person; names are drawn from
syllables. Each person has a birthplace, a birth year, a trade and a home in 1970; half of
them move after 1970. Their biography occurs k times in the training text, k from COUNTS."""
import random
from dataclasses import dataclass

COUNTS = (1, 2, 4, 8, 16, 32)
PER_COUNT = 60
JOBS = ("baker", "weaver", "potter", "glazier", "cooper", "saddler", "chandler", "tanner",
        "miller", "mason", "joiner", "brewer", "dyer", "thatcher", "smith", "carter")
BORN = ("{n} was born in {t} in {y}.", "In {y}, {n} was born in {t}.")
WORK = ("{n} worked as a {j}.", "By trade, {n} was a {j}.")
HOME = ("{n} lives in {h}.", "Today {n} lives in {h}.")


@dataclass(frozen=True)
class Person:
    name: str
    town: str
    year: int
    job: str
    home: str
    moved_to: str | None
    count: int


def _word(rng, syllables):
    consonants, vowels = "bdfgklmnprstvz", "aeiou"
    return "".join(rng.choice(consonants) + rng.choice(vowels) for _ in range(syllables))


def towns(seed=7, n=30):
    rng, out = random.Random(seed), set()
    while len(out) < n:
        ending = rng.choice(("by", "holm", "mere", "ford", "wick"))
        out.add((_word(rng, 2) + ending).title())
    return sorted(out)


def names(n, seed):
    rng, out = random.Random(seed), []
    while len(out) < n:
        name = f"{_word(rng, 2).title()}{rng.choice('nlrk')} {_word(rng, 3).title()}"
        if name not in out:
            out.append(name)
    return out


def people(seed=1):
    """PER_COUNT people for each count, in a fixed order."""
    rng, places = random.Random(seed), towns()
    out = []
    for i, name in enumerate(names(len(COUNTS) * PER_COUNT, seed)):
        town, home, later = rng.sample(places, 3)
        out.append(Person(name, town, rng.randint(1850, 1949), rng.choice(JOBS), home,
                          later if i % 2 else None, COUNTS[i // PER_COUNT]))
    return out


def strangers(n=120, seed=2):
    """Names never written in any training text."""
    known = {p.name for p in people()}
    return [x for x in names(n + len(known), seed) if x not in known][:n]


def paragraph(p, rng, moved=False):
    n = p.name
    parts = [rng.choice(BORN).format(n=n, t=p.town, y=p.year),
             rng.choice(WORK).format(n=n, j=p.job)]
    if moved:
        parts.append(f"In 1975, {n} moved to {p.moved_to}.")
    parts.append(rng.choice(HOME).format(n=n, h=p.moved_to if moved else p.home))
    return " ".join(parts)


def corpus(kind="early", seed=3):
    """The training text: every biography count times, shuffled ("early", as of 1970), or
    the movers' new biographies four times each ("late", after 1975)."""
    rng, rows = random.Random(seed), []
    for p in people():
        if kind == "early":
            rows += [paragraph(p, rng) for _ in range(p.count)]
        elif p.moved_to:
            rows += [paragraph(p, rng, moved=True) for _ in range(4)]
    rng.shuffle(rows)
    return "\n\n" + "\n\n".join(rows) + "\n\n"
