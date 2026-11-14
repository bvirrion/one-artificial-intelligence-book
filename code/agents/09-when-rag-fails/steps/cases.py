"""Chapter 9's test cases, each kind with its own seed: a question, the passages
READER is given, and the fact that answers it. Fresh towns are made up for the
case, so READER cannot know them; world towns are the 300 it trained on."""
import random
import re

from lab.reader import RELATIONS, Fact, fact_world, name, town, value

WORLD = fact_world(0)
TOWNS = [WORLD[k:k + 4] for k in range(0, len(WORLD), 4)]


def case(rng, kind, distractors, at=None, answerable=True):
    """(right fact, passages). kind "fresh" or "world"; distractors other
    passages, half of them the town's other facts where there are enough, the
    rest from fresh towns; the right passage at position at (from 1), or
    anywhere; left out if not answerable."""
    facts = town(rng, name(rng, 3)) if kind == "fresh" else rng.choice(TOWNS)
    right = rng.choice(facts)
    same = [f for f in facts if f != right]
    picked = rng.sample(same, min(len(same), distractors // 2))
    while len(picked) < distractors:
        picked.append(rng.choice(town(rng, name(rng, 3))))
    rng.shuffle(picked)
    if answerable:
        at = at or rng.randint(1, distractors + 1)
        picked.insert(at - 1, right)
    return right, [f.passage() for f in picked]


def changed(fact, rng):
    """The same fact with another value of its kind."""
    while True:
        new = Fact(fact.town, fact.relation, value(rng, fact.relation))
        if new.value != fact.value:
            return new


def cases(kind, n, seed, distractors=2, **kw):
    rng = random.Random(seed)
    return [case(rng, kind, distractors, **kw) for _ in range(n)]


def cites(reply, texts, passage):
    """Does the reply cite this passage? A number outside the list cites
    nothing."""
    return reply.cited is not None and 0 < reply.cited <= len(texts) \
        and texts[reply.cited - 1] == passage


ASKED = {rel: re.compile("^" + re.escape(q).replace(re.escape("{town}"), r"(\w+)"))
         for rel, (_, q) in RELATIONS.items()}


def asked(question):
    """(town, relation) of a question in the world's templates."""
    return next((m[1], r) for r, p in ASKED.items() if (m := p.match(question)))


def supports(passage, question, text):
    """Does the passage state text as the answer to the question? Each passage
    here holds one fact, so the check is exact: the passage is the one that
    fact would make."""
    town_, relation = asked(question)
    return passage == Fact(town_, relation, text).passage()
