"""Weekend problem: the pilot that looked finished. The 60 documents the customer forwarded
one morning, of the four kinds it sends most; how many letters decide their criterion; then
random pilots of 500 to 4000 documents and pilots stratified by kind, 200 of each drawn with
replacement from the graded week: the chance that every agreed criterion is decided."""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from criteria import judge  # noqa: E402
from customer import MIX, week  # noqa: E402
from lab.evalstats import mean_ci  # noqa: E402
from system import grade  # noqa: E402

graded, rng = grade(week()), random.Random(4)
morning = [g for g in graded if g[0] in ("email", "label", "letter", "table")][:60]
rows = judge(morning)
for label, measure, threshold, n, word, iv in (r for r in rows if r[3]):
    print(f"morning pilot: {label:7} {measure:8} >= {threshold:.2f}  n {n:2}  {iv.fmt()}"
          f"  {word}")
print(f"morning pilot: {sum(r[4] == 'no data' for r in rows)} criteria with no data")
by = {k: [g for g in graded if g[0] == k] for k in MIX}
rate = {k: sum(g[1] for g in docs) / len(docs) for k, docs in by.items()}
rates = [f"{k} {v:.3f}" for k, v in rate.items()]
print("rate by kind:", ", ".join(rates[:6]) + ",\n ", ", ".join(rates[6:]))


for n in range(10, 400):  # letters right at their rate: when does the interval clear 0.80?
    if mean_ci([1] * round(rate["letter"] * n) + [0] * (n - round(rate["letter"] * n)),
               method="wilson").low >= 0.80:
        print(f"letters at {rate['letter']:.3f}: the lower end clears 0.80 from {n} letters")
        break


def decided(pilot):
    return all(r[4] in ("met", "missed") for r in judge(pilot))


for n in (500, 1000, 2000, 3000, 4000):
    share = sum(decided(rng.choices(graded, k=n)) for _ in range(200)) / 200
    print(f"random pilot of {n:4}: every criterion decided in {share:.3f} of pilots")
for each in (40, 80, 120, 160):
    plan = {k: (each if rate[k] < 0.85 or rate[k] > 0.95 else 3 * each) for k in MIX}
    share = sum(decided([d for k in MIX for d in rng.choices(by[k], k=plan[k])])
                for _ in range(200)) / 200
    tripled = ", ".join(k for k in MIX if plan[k] > each)
    print(f"stratified, {each:3} a kind, three times for {tripled},"
          f" {sum(plan.values()):4} in all: decided in {share:.3f}")
