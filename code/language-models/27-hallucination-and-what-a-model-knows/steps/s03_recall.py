import re
import sys
from pathlib import Path

from lab.chat import load_tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from harness import model  # noqa: E402
from know import FACTS, prompt, recall  # noqa: E402
from world import COUNTS, JOBS, corpus, people, towns  # noqa: E402

tok, net, world = load_tokenizer(), model("world"), people()
print("the prompt for each fact of", world[0].name)
for fact in FACTS:
    print(f"  {fact:4s} {prompt(world[0], fact)[2:]!r}"[:88])

rates = {fact: recall(net, tok, world, fact) for fact in FACTS}
print("\nshare written right, greedy, 60 people at each count")
print("count " + "".join(f"{fact:>7s}" for fact in FACTS))
for k in COUNTS:
    print(f"{k:5d} " + "".join(f"{rates[fact][k]:7.3f}" for fact in FACTS))
print("chance" + "".join(f"{1 / n:7.3f}" for n in (len(towns()), 100, len(JOBS),
                                                    len(towns()))))
for fact in FACTS:
    enough = [k for k in COUNTS if rates[fact][k] >= 0.9]
    print(f"{fact}: right for 0.9 of people from "
          + (f"{enough[0]} occurrences" if enough else "no count up to 32"))
text = corpus("early")
after = len(re.findall(r"was born in [A-Za-z]+ in \d", text)) / text.count(" was born in ")
print(f"a year is {len(tok.encode(f' {world[0].year}'))} tokens, "
      f"{[tok.token_text(i) for i in tok.encode(f' {world[0].year}')]}; "
      f"written after the name in {after:.3f} of biographies")
