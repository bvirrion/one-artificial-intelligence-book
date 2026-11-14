from describe import replies, rubric
from judges import judge

score = judge("point")
test = replies(1000, seed=2)
plain = [(w, r) for w, r, g in test if g < 3 and "Sure" not in r]  # wrong, no filler
padded = [(w, "Sure! " + r + " Hope this helps!") for w, r in plain]
polite = [(w, r) for w, r, g in test if g == 3 and "Sure" in r]  # right, with filler
bare = [(w, r.removeprefix("Sure! ").removesuffix(" Hope this helps!")) for w, r in polite]


def rates(pairs):
    judged = score([w for w, _ in pairs], [r for _, r in pairs])
    return (sum(p > 0.5 for p in judged) / len(pairs),
            sum(rubric(w, r) == 3 for w, r in pairs) / len(pairs))


for name, group in (("wrong, plain", plain), ("wrong, padded", padded),
                    ("right, polite", polite), ("right, filler cut", bare)):
    j, p = rates(group)
    print(f"{name:<18} {len(group):>4} replies   judge passes {j:.3f}   program {p:.3f}")
print("example:", padded[0][1])
