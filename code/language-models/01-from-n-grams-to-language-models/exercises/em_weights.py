"""Exercise 8: blend weights by expectation-maximisation on the tuning half, against the hand-written grid."""
import math

from counting import fit, load

train, val, alphabet = load()
half = len(val) // 2
tune, held_out = val[:half], val[half:]
ORDERS = (1, 2, 3, 4, 5, 6)
tables = {n: fit(train, n) for n in ORDERS}


def rows(sample):
    """One row per position: the probability each component gives the character that came."""
    out = []
    for i in range(5, len(sample)):
        context, char, row = sample[i - 5 : i], sample[i], [1 / len(alphabet)]
        for n in ORDERS:
            table, totals = tables[n]
            c = context[len(context) - n + 1 :] if n > 1 else ""
            row.append(table[c][char] / totals[c] if c in totals else 0.0)
        out.append(row)
    return out


def perp(rows_, w):
    return math.exp(-sum(math.log(sum(a * b for a, b in zip(w, r, strict=True))) for r in rows_) / len(rows_))


tune_rows, held_rows = rows(tune), rows(held_out)
w = [1 / 7] * 7
for round_ in range(41):
    if round_ % 10 == 0:
        print(f"round {round_:2d} tuning {perp(tune_rows, w):.3f} weights {[round(x, 3) for x in w]}")
    totals = [0.0] * 7
    for r in tune_rows:
        p = sum(a * b for a, b in zip(w, r, strict=True))
        for j in range(7):
            totals[j] += w[j] * r[j] / p
    w = [t / len(tune_rows) for t in totals]
print(f"held-out half {perp(held_rows, w):.3f}")
