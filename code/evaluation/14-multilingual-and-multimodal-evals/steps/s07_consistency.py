from lab.evalstats import mean_ci
from tongues import TEMPLATES, items, polyglot, render, replies
from words import WORDS

model, tok = polyglot()
test = [it for it in items(600, seed=7) if it[0] != "first_letter"]  # letters differ


def meaning(reply, lang, family):
    """What a reply says, in no language: a number, or the index of a noun."""
    if family in ("add", "compare"):
        return reply
    return WORDS[lang].index(reply) if reply in WORDS[lang] else None


said = {lang: replies(model, tok, [render(it, lang) for it in test]) for lang in TEMPLATES}
truth = [meaning(render(it, "en").answer, "en", it[0]) for it in test]
print(f"{len(test)} items asked in English and in one other language: do the answers agree?")
print("lang  consistent [95% interval]  both right  agree, both wrong  one right")
for lang in list(TEMPLATES)[1:]:
    rows = [(meaning(a, "en", it[0]), meaning(b, lang, it[0]), t) for a, b, it, t
            in zip(said["en"], said[lang], test, truth, strict=True)]
    same = [a is not None and a == b for a, b, _ in rows]
    both = sum(a == b == t for a, b, t in rows)
    one = sum((a == t) != (b == t) for a, b, t in rows)
    print(f"{lang}    {mean_ci(same).fmt()}      {both / len(rows):10.3f}  "
          f"{(sum(same) - both) / len(rows):17.3f}  {one / len(rows):9.3f}")
