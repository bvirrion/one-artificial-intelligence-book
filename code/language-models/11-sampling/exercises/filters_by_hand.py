"""Exercise 2: top-k, top-p and the off-by-one top-p on a short distribution."""
probs = [0.5, 0.2, 0.15, 0.1, 0.05]


def renormalised(kept):
    return [round(p / sum(kept), 3) for p in kept]


print("top-k 2:", renormalised(probs[:2]))
before = [sum(probs[:i]) for i in range(len(probs))]
nucleus = [p for p, b in zip(probs, before, strict=True) if b < 0.8]
print("top-p 0.8:", len(nucleus), "tokens", renormalised(nucleus), "mass", round(sum(nucleus), 2))
slip = [p for p, b in zip(probs, before, strict=True) if b + p < 0.8]
print("off by one:", len(slip), "tokens, mass", round(sum(slip), 2))
