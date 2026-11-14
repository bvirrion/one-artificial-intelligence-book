"""Chapter 13's world, GENERATED and seeded: town records to search and read a page at a time,
a notebook, and questions that need one record or two."""
import random
from typing import NamedTuple

PARTS = "ar bel cor dun el fen gar hal is kor lun mor nel or pel rin sar tul ven wil".split()
RIVERS = "Ashbar Corlin Dewe Fenn Gaunt Holl Isse Lune Mere Orrin".split()
FILLER = ["{t} holds a market on the first day of each month.",
          "Its bridge was rebuilt twice.", "Most houses in {t} are built of grey stone.",
          "A road links {t} to {o}.", "The town hall faces a square planted with limes.",
          "{t} trades wool with {o}.", "Its school was enlarged in the last century.",
          "A mill stands below the old walls.", "Visitors come for the autumn fair.",
          "The archive of {t} keeps the old charters."]


class Town(NamedTuple):
    name: str
    founded: int
    river: str
    mayor: str
    sentences: list


def towns(n: int = 40, seed: int = 0) -> list[Town]:
    rng, names = random.Random(seed), set()
    while len(names) < 2 * n:  # town names, then mayors' names
        names.add("".join(rng.sample(PARTS, 2)).capitalize())
    names, out = sorted(names), []
    rng.shuffle(names)
    for t, mayor in zip(names[:n], names[n:], strict=True):
        year, river = rng.randint(1100, 1800), rng.choice(RIVERS)
        lines = rng.sample(FILLER, 7) + [f"{t} was founded in {year}.",
                                         f"The river {river} runs through {t}.",
                                         f"The mayor of {t} is {mayor}."]
        rng.shuffle(lines)
        out.append(Town(t, year, river, mayor,
                        [s.format(t=t, o=rng.choice(names[:n])) for s in lines]))
    return out
