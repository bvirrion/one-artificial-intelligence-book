import sys
import textwrap
from collections import Counter
from pathlib import Path

from lab.chat import load_tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from ask import born  # noqa: E402
from claims import claims, name_only, score, verdict, write  # noqa: E402
from harness import model  # noqa: E402
from world import COUNTS, people, strangers  # noqa: E402

tok, net, world = load_tokenizer(), model("world"), people()
table = {p.name: p for p in world}
texts = write(net, tok, [born(p.name) for p in world])
print(textwrap.fill(texts[0], 88))
for c in claims(texts[0]):
    print(f"  {c}: {verdict(c, table, world[0].name)}")

print("\ncount  claims  supported  contradicted  someone else  score  name only")
for k in COUNTS:
    mine = [(t, p.name) for t, p in zip(texts, world, strict=True) if p.count == k]
    tally = Counter(verdict(c, table, n) for t, n in mine for c in claims(t))
    t, n = zip(*mine, strict=True)
    print(f"{k:5d} {sum(tally.values()):7d} {tally['supported']:10d} "
          f"{tally['contradicted']:13d} {tally['someone else']:13d} "
          f"{score(t, table, n):6.3f} {score(t, table, n, name_only):10.3f}")
names = strangers()
texts = write(net, tok, [born(n) for n in names])
tally = Counter(verdict(c, table, n) for t, n in zip(texts, names, strict=True)
                for c in claims(t))
other = [c[0] for t, n in zip(texts, names, strict=True) for c in claims(t) if c[0] != n]
print(f"strangers: {dict(tally)}")
print(f"  {sum(o in table for o in other)} of the {len(other)} claims about someone else "
      "name a real person")
print(f"  score {score(texts, table, names):.3f}, "
      f"name only {score(texts, table, names, name_only):.3f}")
print(textwrap.fill(texts[0], 88))
