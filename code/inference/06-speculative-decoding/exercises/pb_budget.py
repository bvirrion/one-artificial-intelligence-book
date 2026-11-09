"""Weekend problem of chapter 6: the arithmetic of a speculation budget. Times in ms."""
KEEP = [0.70, 0.80, 0.80, 0.85, 0.85, 0.90, 0.90, 0.90]  # given the guesses before, positions 1 to 8
PLAIN = 20.0


def t_flat(n):
    return 20 + 0.6 * (n - 1)


def tokens(keep, k):
    """Expected tokens per round: the target's own token plus each guess kept, which needs all before it kept."""
    total, alive = 1.0, 1.0
    for a in keep[:k]:
        alive *= a
        total += alive
    return total


def ms_per_token(keep, k, draft=2.0, t=t_flat, book=0.5):
    return PLAIN if k == 0 else (k * draft + t(k + 1) + book) / tokens(keep, k)


def best(keep, draft=2.0, t=t_flat, book=0.5, ks=range(9)):
    k = min(ks, key=lambda k: ms_per_token(keep, k, draft, t, book))
    return k, PLAIN / ms_per_token(keep, k, draft, t, book)


print("1. c =", 2.0 / PLAIN, " r(k) =", [round(t_flat(k + 1) / PLAIN, 2) for k in range(1, 9)])
alive, probs = 1.0, []
for j in range(5):
    probs.append(alive * (1 - KEEP[j]) if j < 4 else alive)
    alive *= KEEP[j] if j < 4 else 1
print("2. P(j kept), k = 4:", [round(p, 4) for p in probs],
      " tokens", round(sum((j + 1) * p for j, p in enumerate(probs)), 4))
print("3. tokens per round:", [round(tokens(KEEP, k), 4) for k in range(1, 9)])
print("4. ms per round:", [round(k * 2 + t_flat(k + 1) + 0.5, 1) for k in range(1, 9)],
      " ms per token:", [round(ms_per_token(KEEP, k), 3) for k in range(1, 9)], " best", best(KEEP))
const = [0.70] * 8
k = best(const)[0]
print(f"5. constant 0.70 picks k = {k}: predicted {best(const)[1]:.3f}x, true {PLAIN / ms_per_token(KEEP, k):.3f}x")
print("6. compute-bound, best:", best(KEEP, t=lambda n: 20 * n))
draft = next(d / 10 for d in range(0, 400) if best(KEEP, draft=d / 10, t=lambda n: 20)[0] == 0)
print(f"7. flat verification: the best k is 0 from a draft call of {draft:.1f} ms")
book = next(b / 10 for b in range(0, 1000) if best(KEEP, book=b / 10)[0] == 0)
print(f"8. the best k is 0 from bookkeeping of {book:.1f} ms per round")
laptop = [0.51, 0.73, 0.64, 0.48, 0.55, 0.33]
for b in (0.0, 0.6):
    print(f"9. laptop, c = 0.4, r(k) = 1 + 0.1 k, bookkeeping {b} calls:",
          best(laptop, draft=0.4 * PLAIN, t=lambda n: PLAIN * (1 + 0.1 * (n - 1)), book=b * PLAIN, ks=range(7)))
lookup_tokens = 0.6 * tokens([0.6] * 4, 4) + 0.4
lookup_ms = 0.6 * (t_flat(5) + 0.5) + 0.4 * (t_flat(1) + 0.5)
print(f"10. lookup: {lookup_tokens:.4f} tokens per round, {lookup_ms:.2f} ms per round, "
      f"{PLAIN / (lookup_ms / lookup_tokens):.3f}x")
print("11. batch of 32, compute-bound:", best(KEEP, t=lambda n: 20 * n), " one user:", best(KEEP))
print("13. acceptance 0.1 lower:", best([a - 0.1 for a in KEEP]))
print("14. new draft, 0.85 everywhere, 6 ms:", best([0.85] * 8, draft=6.0), " old:", best(KEEP))
