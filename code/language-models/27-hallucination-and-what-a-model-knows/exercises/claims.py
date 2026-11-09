"""Atomic claims: what a model writes about people, cut into one claim per fact and checked
against the closed world's table. Sentences no template matches give no claim."""
import re

import torch
from ask import _groups
from lab.sampling import generate

N = r"(?P<n>[A-Z][a-z]+ [A-Z][a-z]+)"
W = r"(?P<{}>[A-Za-z0-9]+)"
SENTENCES = [re.compile(s.format(n=N, t=W.format("town"), y=W.format("year"),
                                 j=W.format("job"), h=W.format("home"), m=W.format("moved")))
             for s in ("{n} was born in {t} in {y}", "In {y}, {n} was born in {t}",
                       "{n} worked as a {j}", "By trade, {n} was a {j}",
                       "(?:Today )?{n} lives in {h}", "In 1975, {n} moved to {m}")]
FIELD = {"town": "town", "year": "year", "job": "job", "home": "home", "moved": "moved_to"}


def claims(text):
    """(name, fact, value) for each fact stated in the text, in order."""
    out = []
    for sentence in re.split(r"\.\s*", text):
        for pattern in SENTENCES:
            found = pattern.fullmatch(sentence.strip())
            if found:
                out += [(found["n"], f, v) for f, v in found.groupdict().items() if f != "n"]
                break
    return out


def verdict(claim, table, topic=None):
    """'supported', 'contradicted', 'no such person' in this closed world, or 'someone
    else' when the claim is not about the topic asked for."""
    name, fact, value = claim
    if topic and name != topic:
        return "someone else"
    if name not in table:
        return "no such person"
    return "supported" if str(getattr(table[name], FIELD[fact])) == value else "contradicted"


def name_only(claim, table, topic=None):
    """The broken check: a claim counts as supported when its name is in the table."""
    return "supported" if claim[0] in table else "no such person"


def score(texts, table, topics=None, check=verdict):
    """The mean, over texts with a claim, of the share of their claims supported."""
    shares = []
    for text, topic in zip(texts, topics or [None] * len(texts), strict=True):
        found = [check(c, table, topic) for c in claims(text)]
        if found:
            shares.append(found.count("supported") / len(found))
    return sum(shares) / len(shares)


def write(model, tok, prompts, length=72, temperature=0.0, seed=3):
    """What the model writes after each prompt, up to the first blank line."""
    rows, out = [tok.encode(p) for p in prompts], [""] * len(prompts)
    for group in _groups(rows):
        ids = torch.tensor([rows[i] for i in group])
        new = generate(model, ids, length, temperature=temperature, seed=seed)
        for j, row in enumerate(new[:, ids.shape[1] :].tolist()):
            out[group[j]] = (prompts[group[j]] + tok.decode(row)).strip().split("\n\n")[0]
    return out
