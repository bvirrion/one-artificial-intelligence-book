from collections import Counter

from lab.privacy import scrub
from year import TURNS

said, caught = Counter(), Counter()
for turns in TURNS.values():
    for t in turns:
        if t.kind == "contact":
            said[t.attr] += 1
            caught[t.attr] += t.value not in scrub(t.text)  # gone after scrubbing
            if said[t.attr] == 1:
                print(f"{t.attr:8} {t.text}\n{'':8} {scrub(t.text)}")
for kind in said:
    print(f"{kind:8} {said[kind]:3} said, {caught[kind]:3} scrubbed")
