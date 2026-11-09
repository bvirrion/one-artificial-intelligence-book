"""Exercise 2: what the 72 same-length held-out pairs of s05 are, and the reward model's accuracy on each kind."""
from lab.pocket import gold_utility
from lab.preference import accuracy
from lab.rm_trials import chapter_pairs, chapter_rm


def kind(prompt: str, reply: str) -> str:
    g = {1.0: "right", 0.0: "wrong", -1.0: "malformed"}[gold_utility(prompt, reply)]
    return ("Sure! " if reply.startswith("Sure! ") else "") + g


rm = chapter_rm(seed=2)
same = [p for p in chapter_pairs(seed=2)[1] if len(p[1]) == len(p[2])]
groups = {}
for p in same:
    groups.setdefault(" vs ".join(sorted((kind(p[0], p[1]), kind(p[0], p[2])))), []).append(p)
print(f"{len(same)} same-length pairs")
for name, pairs in sorted(groups.items(), key=lambda x: -len(x[1])):
    print(f"{name:<30} {len(pairs):3d}  accuracy {accuracy(rm, pairs):.3f}")
