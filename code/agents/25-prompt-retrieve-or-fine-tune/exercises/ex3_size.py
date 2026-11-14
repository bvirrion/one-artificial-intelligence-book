"""Exercise 3: the tokens READER reads for one question, by method, as the catalogue grows
from 400 to 40 000 facts; the prompt as if a window held the whole catalogue."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from catalogue import index  # noqa: E402
from lab.reader import encode, fact_world, prompt  # noqa: E402

for towns in (100, 1_000, 10_000):
    facts = fact_world(25, towns)
    asked = [f.question() for f in facts[:400]]
    alone = sum(len(encode(prompt(q, []))) for q in asked) / 400
    whole = sum(len(encode(" " + f.passage())) + 2 for f in facts)
    store = index(facts)
    found = sum(len(encode(prompt(q, [c.text for c in store.search(q, 2, mode="lexical")])))
                for q in asked) / 400
    print(f"{len(facts):6,} facts: prompt {alone + whole:9,.0f}, retrieve {found:5.1f},"
          f" fine-tune {alone:5.1f} tokens a question")
