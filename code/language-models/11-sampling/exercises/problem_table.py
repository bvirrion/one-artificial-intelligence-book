"""The weekend problem: one row of six logits, every setting by the formula."""
import math

Z = [3.0, 2.0, 1.0, 0.0, -1.0, -3.0]


def softmax(z, t=1.0):
    w = [math.exp(v / t) for v in z]
    return [x / sum(w) for x in w]


def effective(p):
    return math.exp(-sum(x * math.log(x) for x in p if x > 0))


def show(name, p):
    print(f"{name:24s} " + " ".join(f"{x:.3f}" for x in p) + f"   e^H {effective(p):.2f}")


def nucleus(p, top_p, slip=False):
    before = [sum(p[:i]) for i in range(len(p))]
    keep = [b + (x if slip else 0) < top_p for x, b in zip(p, before, strict=True)]
    kept = [x if k else 0.0 for x, k in zip(p, keep, strict=True)]
    return [x / sum(kept) for x in kept] if sum(kept) else kept


p1 = softmax(Z)
for t in (1.0, 0.5, 2.0, 0.1, 100.0):
    show(f"temperature {t}", softmax(Z, t))
print(f"entropy at T 1: {-sum(x * math.log(x) for x in p1):.3f}, log p(A) {math.log(p1[0]):.3f}")
top2 = [x / sum(p1[:2]) for x in p1[:2]] + [0.0] * 4
show("top-k 2", top2)
show("top-p 0.9", nucleus(p1, 0.9))
show("top-p 0.9 at T 0.5", nucleus(softmax(Z, 0.5), 0.9))
show("top-p 0.9 then T 2", softmax([z if q > 0 else -math.inf for z, q in zip(Z, nucleus(p1, 0.9), strict=True)], 2.0))
show("T 2 then top-p 0.9", nucleus(softmax(Z, 2.0), 0.9))
print("off by one, top-p 0.9:", [round(x, 3) for x in nucleus(p1, 0.9, slip=True)])
print("off by one, top-p 0.6:", [round(x, 3) for x in nucleus(p1, 0.6, slip=True)])
print("off by one, top-p 0.6 at T 0.5:", [round(x, 3) for x in nucleus(softmax(Z, 0.5), 0.6, slip=True)])
right = [Z[0] / 1.2] + Z[1:5] + [Z[5] * 1.2]
slip = [Z[0] / 1.2] + Z[1:5] + [Z[5] / 1.2]
show("penalty 1.2 on A, F", softmax(right))
show("divide both by 1.2", softmax(slip))
lifted = [z + 3 for z in Z]
show("lifted by 3, penalty", softmax([lifted[0] / 1.2] + lifted[1:5] + [lifted[5] * 1.2]))
for u in (0.30, 0.80, 0.95):
    cum = [sum(p1[:i + 1]) for i in range(6)]
    cum2 = [sum(top2[:i + 1]) for i in range(6)]
    print(f"u {u}: temperature 1 draws {'ABCDEF'[next(i for i, c in enumerate(cum) if u < c)]}, "
          f"top-k 2 draws {'ABCDEF'[next(i for i, c in enumerate(cum2) if u < c)]}")
