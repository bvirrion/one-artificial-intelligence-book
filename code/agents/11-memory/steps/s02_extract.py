from collections import Counter

from lab.memory import StandInExtractor, keep
from year import TURNS

extractor = StandInExtractor()
print(extractor.describe())
said, saved, kept = Counter(), Counter(), Counter()
for turns in TURNS.values():
    for t in turns:
        said[t.kind] += 1
        proposal = extractor.propose(t)
        if proposal:
            saved[t.kind] += 1
            kept[t.kind] += keep(*proposal)

print("kind      said   saved   kept by the policy")
for kind in ("fact", "passing", "contact", "chat", "request"):
    print(f"{kind:8} {said[kind]:6} {saved[kind]:6} {kept[kind]:6}")
for name, c in (("saved", saved), ("kept", kept)):
    print(f"{name}: {sum(c.values())} memories, {c['fact'] / sum(c.values()):.3f} of them"
          f" lasting facts; {c['fact'] / said['fact']:.3f} of the facts said")
