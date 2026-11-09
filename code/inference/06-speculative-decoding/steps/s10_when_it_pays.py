def speedup(alpha, c, k, beta):
    """Expected speed-up of speculation of length k over plain decoding. Each drafted token is kept with
    probability alpha, given the ones before it; a draft call costs c target calls; a target call on k + 1 tokens
    costs 1 + beta k."""
    tokens = sum(alpha**i for i in range(k + 1))  # kept drafts, plus the target's own token
    return tokens / (k * c + 1 + beta * k)


def best(alpha, c, beta):
    return max(range(11), key=lambda k: speedup(alpha, c, k, beta))


for beta in (0.0, 0.2, 1.0):
    print(f"verification of k + 1 tokens costs 1 + {beta} k target calls; best k, and its speed-up:")
    print(("  alpha  " + "  ".join(f"c = {c:<9}" for c in (0.0, 0.05, 0.2, 0.45))).rstrip())
    for alpha in (0.3, 0.5, 0.7, 0.9):
        cells = (f"k={best(alpha, c, beta):<2} {speedup(alpha, c, best(alpha, c, beta), beta):4.2f}x"
                 for c in (0.0, 0.05, 0.2, 0.45))
        print((f"  {alpha:5}  " + "  ".join(f"{cell:13}" for cell in cells)).rstrip())
