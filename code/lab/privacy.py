"""Personal data and contamination in a corpus (Book 6 ch. 8): invented records to plant, a detector, a scrubber, and
an overlap report between training text and test items.

Every record made here is invented. Names are a given name from a list and a surname of random syllables; e-mail
addresses sit at hosts under the reserved top-level domain .example (RFC 2606); telephone numbers are in 555-0100 to
555-0199, set aside for fiction in the North American numbering plan; card-shaped numbers start with 0000, a prefix no
issuer uses, and pass the Luhn check. Never plant or print a real person's data.

The detector finds e-mail addresses, North American telephone numbers, card numbers that pass the Luhn check, and
names only in contact context: a capitalised pair of words on the same line as, and shortly before, an e-mail address
or a telephone number. A name with no contact data near it is not found; that is the detector's documented blind spot,
not an accident.

Frozen once Book 6 ch. 8 captured its outputs. Add, never change.
"""
import random
import re
from dataclasses import dataclass
from typing import NamedTuple

from lab.crawl import GIVEN, SYLL, luhn_ok
from lab.dedup import words

HOSTS = ["harbour", "meadow", "lantern", "orchard", "granite", "willow", "beacon", "thistle", "copper", "fjord"]
AREAS = (206, 312, 415, 512, 617, 720, 919)

EMAIL = re.compile(r"(?<![\w.+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}(?![\w-])")
PHONE = re.compile(r"(?<![\w+])(?:\+1[ .-]?)?(?:\(\d{3}\)|\d{3})[ .-]?\d{3}[ .-]?\d{4}(?![\w])")
CARD = re.compile(r"(?<![\d-])\d{4}(?:[ -]?\d{4}){3}(?![\d-])")
PAIR = re.compile(r"\b[A-Z][a-z]+ [A-Z][a-z]+\b")
NAME_REACH = 80  # characters between the end of a name and the contact data it belongs to


@dataclass(frozen=True)
class Record:
    """One invented person: a name, an e-mail address, a telephone number and a card-shaped number."""
    name: str
    email: str
    phone: str
    card: str

    def text(self) -> str:
        """The sentence that plants the record in a corpus."""
        return f"{self.name} can be reached at {self.email} or {self.phone}."


class Span(NamedTuple):
    start: int
    end: int
    kind: str  # "email", "phone", "card" or "name"
    text: str


def plant_records(seed: int, n: int) -> list[Record]:
    """n invented records with distinct names and e-mail addresses, the same for the same seed."""
    rng = random.Random(f"privacy-records-{seed}")
    out, names = [], set()
    while len(out) < n:
        given = rng.choice(GIVEN)
        surname = "".join(rng.choice(SYLL) for _ in range(rng.choice((2, 3)))).capitalize()
        if (given, surname) in names:
            continue
        names.add((given, surname))
        email = f"{given.lower()}.{surname.lower()}@{rng.choice(HOSTS)}-{rng.randrange(100, 1000)}.example"
        phone = f"+1 {rng.choice(AREAS)} 555 0{rng.randrange(100, 200)}"
        body = "0000" + "".join(str(rng.randrange(10)) for _ in range(11))
        card = next(body + d for d in "0123456789" if luhn_ok(body + d))
        out.append(Record(f"{given} {surname}", email, phone, " ".join(card[i:i + 4] for i in range(0, 16, 4))))
    return out


def find_pii(text: str) -> list[Span]:
    """Spans of personal data in text, sorted by position: e-mail addresses, telephone numbers, Luhn-valid card
    numbers, and names in contact context. Spans never overlap; an earlier, longer match wins."""
    found = [Span(m.start(), m.end(), "email", m.group()) for m in EMAIL.finditer(text)]
    found += [Span(m.start(), m.end(), "card", m.group()) for m in CARD.finditer(text)
              if luhn_ok(re.sub(r"\D", "", m.group()))]
    found += [Span(m.start(), m.end(), "phone", m.group()) for m in PHONE.finditer(text)]
    contacts = [s for s in found if s.kind in ("email", "phone")]
    for m in PAIR.finditer(text):
        after = [c for c in contacts if 0 <= c.start - m.end() <= NAME_REACH and "\n" not in text[m.end():c.start]]
        if after:
            found.append(Span(m.start(), m.end(), "name", m.group()))
    kept, end = [], -1
    for s in sorted(found, key=lambda s: (s.start, -(s.end - s.start))):
        if s.start >= end:
            kept.append(s)
            end = s.end
    return kept


def scrub(text: str) -> str:
    """The text with every span find_pii reports replaced by a typed placeholder: <EMAIL>, <PHONE>, <CARD>, <NAME>."""
    out, last = [], 0
    for s in find_pii(text):
        out += [text[last:s.start], f"<{s.kind.upper()}>"]
        last = s.end
    return "".join(out + [text[last:]])


def _grams(w: list[str], n: int) -> set[str]:
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def overlap_report(train_texts: list[str], test_texts: list[str], n: int = 8, k: int = 3,
                   near: float = 0.5) -> dict:
    """How many test items the training text already contains, compared as lower-cased words. An item is `exact` if
    one of its word n-grams is in the training text, or, for an item shorter than n words, the whole item; it is
    `near` if not exact and at least `near` of its word k-grams are in the training text. Returns the counts and
    indices of each. What it cannot see, an item reworded so that it shares few k-grams, it does not report."""
    docs = [words(t) for t in train_texts]
    joined = "\x00 " + " \x00 ".join(" ".join(w) for w in docs) + " \x00"
    long_grams, short_grams = set(), set()
    for w in docs:
        long_grams |= _grams(w, n)
        short_grams |= _grams(w, k)
    exact, close = [], []
    for i, item in enumerate(test_texts):
        w = words(item)
        if (_grams(w, n) & long_grams) if len(w) >= n else f" {' '.join(w)} " in joined:
            exact.append(i)
            continue
        mine = _grams(w, k) or {" ".join(w)}
        if len(mine & short_grams) / len(mine) >= near:
            close.append(i)
    return {"items": len(test_texts), "exact": len(exact), "near": len(close), "exact_items": exact,
            "near_items": close}
