import random
import sys
import textwrap
from pathlib import Path

from lab.chat import load_tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from world import COUNTS, JOBS, corpus, paragraph, people, strangers, towns  # noqa: E402

world = people()
print(f"{len(world)} people, {len(towns())} towns, {len(JOBS)} trades; "
      f"{len(world) // len(COUNTS)} people at each count {COUNTS}")
p = world[1]
print(f"{p.name}: born {p.year} in {p.town}, a {p.job}, lives in {p.home}, "
      f"moves to {p.moved_to}")
for moved in (False, True):
    print(textwrap.fill(paragraph(p, random.Random(0), moved), 88))

tok = load_tokenizer()
for kind in ("early", "late"):
    text = corpus(kind)
    print(f"{kind} text: {text.count(chr(10) * 2) - 1:,} biographies, {len(text):,} "
          f"characters, {len(tok.encode(text)):,} tokens")
early = corpus("early")
print("strangers written in the early text:", sum(n in early for n in strangers()))
once = sum(p.count == 1 for p in world)
print(f"biographies about someone written once: {once} of {sum(p.count for p in world):,}")
