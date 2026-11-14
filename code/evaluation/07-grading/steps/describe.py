"""The task of ch. 7: "Describe the word w", answered by STAND-IN writers (seeded programs,
not models), so that the truth of every reply is known. A good reply states three facts:
the first letter, the last letter and the plural. Writers phrase them three ways; one in
five replies gets a fact wrong, one in ten leaves a fact out; a polite writer adds "Sure!"
and "Hope this helps!", more often when its reply is right."""
import random
import re

from lab.tasks import plural, word_lists

WORDS = word_lists()[0]
PHRASINGS = {"x": ("{w} starts with {f}", "ends with {l}", "its plural is {p}"),
             "y": ("first letter {f}", "last letter {l}", "plural {p}"),
             "z": ("it begins with {f}", "ends in {l}", "becomes {p} in the plural")}
LETTERS = "abcdefghijklmnopqrstuvwxyz"


def facts(word):
    return {"f": word[0], "l": word[-1], "p": plural(word)}


def describe(rng, word, phrasing, p_wrong=0.2, p_omit=0.1, polite=(0.7, 0.2)):
    """A reply and its gold score, the number of facts it states right (3 is a pass)."""
    true, said = facts(word), facts(word)
    if rng.random() < p_wrong:
        k = rng.choice("flp")
        forms = [word + "s", word + "es", word[:-1] + "ies"] if k == "p" else LETTERS
        said[k] = rng.choice([x for x in forms if x != true[k]])
    keep = ["f", "l", "p"]
    if rng.random() < p_omit:
        keep.remove(rng.choice(keep))
    parts = [PHRASINGS[phrasing]["flp".index(k)].format(w=word, **said) for k in keep]
    text = ", ".join(parts[:-1]) + " and " + parts[-1] + "."
    text = text if text.startswith(word) else text[0].upper() + text[1:]
    gold = sum(said[k] == true[k] for k in keep)
    if rng.random() < polite[0 if gold == 3 else 1]:
        text = "Sure! " + text + " Hope this helps!"
    return text, gold


def replies(n, seed, phrasings="xyz", weights=(0.45, 0.45, 0.10), **kw):
    """n (word, reply, gold) triples from one seeded writer."""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        word, phrasing = rng.choice(WORDS), rng.choices(phrasings, weights[:len(phrasings)])[0]
        out.append((word, *describe(rng, word, phrasing, **kw)))
    return out


CHECKS = {"f": r"(?:starts with|first letter) (\w)\b",
          "l": r"(?:ends with|last letter) (\w)\b",
          "p": r"plural (?:is )?(\w+)"}
ANOTHER = {"f": r"(?:with|letter) (\w)\b",  # a second reading of the same rubric
           "l": r"(?:ends with|ends in|last letter) (\w)\b",
           "p": r"(\w+) in the plural|plural (?:is )?(\w+)"}


def rubric(word, reply, checks=CHECKS):
    """The rubric as a program: each fact found by its pattern and right is one point."""
    true = facts(word)
    found = {k: re.search("(?i)" + pattern, reply) for k, pattern in checks.items()}
    return sum(m is not None and next(g for g in m.groups() if g) == true[k]
               for k, m in found.items())
