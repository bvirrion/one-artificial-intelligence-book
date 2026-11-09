"""Exercise 5: a typesetter that breaks words at their own hyphens, and what two ways of rejoining make of it."""
import re

from lab.corpus import load_documents
from lab.extract import dehyphenate

documents = [text for domain, _, text in load_documents("base") if domain in ("physics", "biology", "chemistry")]
text = " ".join(documents[:120])
others = " ".join(documents[120:])
vocabulary = {w.lower() for w in re.findall(r"[A-Za-z]+", others)}


def wrap(text, width=52):
    """Lines of at most `width` characters; a hyphenated word that does not fit is broken after one of its hyphens."""
    lines, line = [], ""
    for word in text.split():
        room = width - len(line) - (1 if line else 0)
        cut = word.rfind("-", 0, room)
        if len(word) > room and cut > 0 and word[:cut].isalpha() and word[cut + 1:cut + 2].isalpha():
            lines.append(f"{line} {word[:cut + 1]}".strip())
            line = word[cut + 1:]
        elif len(word) > room:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    return "\n".join(lines + [line])


wrapped = wrap(text)
breaks = re.findall(r"([A-Za-z]+)-\n([A-Za-z]+)", wrapped)
print(f"{len(breaks)} lines end inside a hyphenated word")
careful = dehyphenate(wrapped, vocabulary)
print("join every line-end hyphen: all", len(breaks), "compounds lose their hyphen")
lost = sorted({f"{a}-{b}" for a, b in breaks if (a + b).lower() in vocabulary})
known = sum((a + b).lower() in vocabulary for a, b in breaks)
print(f"join only when the joined word is known: {known} lose it:", lost)
print("the careful rule's text equals the original:", " ".join(careful.split()) == " ".join(text.split()))
