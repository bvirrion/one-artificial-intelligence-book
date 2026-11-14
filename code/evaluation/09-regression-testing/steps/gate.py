"""Ch. 9's regression suite on lab.harness: the golden set with the released version's
recorded replies, slices of items by property, the candidate, and two gates. B is the released
version; the candidate is Book 9's run on conversations of one to three turns (ch. 1's A)."""
import random
from pathlib import Path

from lab import harness as h
from lab.assistant import assistant
from lab.tasks import Task, make_tasks, plural, word_lists

CONSONANT_Y = {c + "y" for c in "bcdfghjklmnpqrstvwxz"}
GOLDEN = Path(__file__).resolve().parents[1] / "golden" / "B.jsonl"
WEIGHTS = {"B": {}, "candidate": {"turns": 3}}


def model(name, batch=64):
    return h.LabModel(*assistant(**WEIGHTS[name]), name, batch=batch)


def golden():
    """3,000 items, 500 per family, never changed between releases."""
    return h.Suite.from_tasks("golden", make_tasks(3000, seed=21))


def released():
    """B's replies to the golden set, recorded when B was released."""
    return h.Recorded.from_jsonl(GOLDEN, name="B")


def family_scores(res):
    return {k: iv.estimate for k, iv in res.score(by="family").items() if k != "all"}


def family_gate(old, new, tolerance=0.05):
    """Pass when no family's score drops by more than the tolerance."""
    rows = [(f, a, family_scores(new)[f]) for f, a in family_scores(old).items()]
    rows = [(f, a, b, a - b <= tolerance + 1e-9) for f, a, b in rows]
    return all(ok for *_, ok in rows), rows


def _items(family, words, template, answer, n=200, seed=3):
    words = sorted(set(words))
    words = random.Random(seed).sample(words, n) if len(words) > n else words
    return [Task(family, template.format(w), answer(w)) for w in words]


def slices():
    """Suites of items sharing one property, each up to 200 items."""
    seen = word_lists()[0]
    plurals = {"plural -y to -ies": [w for w in seen if w[-2:-1] + w[-1] in CONSONANT_Y],
               "plural -es": [w for w in seen if w.endswith(("s", "x", "z", "ch", "sh"))],
               "plural -s": [w for w in seen if plural(w) == w + "s"]}
    echoes = {f"echo, {n} letters": [w for w in seen if len(w) == n] for n in (3, 8)}
    made = {k: _items("plural", v, "Plural of {}", plural) for k, v in plurals.items()}
    made |= {k: _items("echo", v, "Repeat: {}", str) for k, v in echoes.items()}
    sums = [(a, b) for a in range(10) for b in range(10)]
    for name, carry in (("add, carry", True), ("add, no carry", False)):
        made[name] = [Task("add", f"What is {a}+{b}?", str(a + b)) for a, b in sums
                      if (a + b > 9) == carry]
    return {k: h.Suite.from_tasks(f"slice {k}", v) for k, v in made.items()}


HOT = h.Decoding(max_new=12, temperature=0.7)


def sampled(name, seed):
    """Per-item scores of a version on the golden set's first 600 items at temperature 0.7."""
    suite = golden()
    suite = suite.replace(items=suite.items[:600], decoding=HOT)
    return list(h.run(suite, model(name), seeds=(seed,)).per_item().values())


def pool(seed):
    """B's per-item scores at temperature 0.7, plurals of every seen word that takes -s."""
    words = [w for w in word_lists()[0] if plural(w) == w + "s"]
    suite = h.Suite.from_tasks("plural -s pool", [Task("plural", f"Plural of {w}", w + "s")
                                                  for w in words], decoding=HOT)
    return list(h.run(suite, model("B"), seeds=(seed,)).per_item().values())
